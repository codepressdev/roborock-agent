"""Optional single-pass local comparison. Only aggregate.json contains public fields."""

import json
from collections import Counter
from pathlib import Path

import debris_model as dm
import family_pack
import floor_policy
import fresh_match
import fresh_real
import fresh_pack
import fresh_replay
import generate_family
import hazards
import review_packet as audit
import target_compare
import train_family
from localio import MB, cv
from review_packet import require

VERSION = "fresh-1"


def detector_runs(args):
    return getattr(args, "detector_run", None)


def inputs(args):
    if detector_runs(args):
        fresh_real.single_thread()
    info, _ = generate_family.open_plan(args.plan, args.plan_pin)
    lock = dict(
        version=VERSION,
        command=args.command,
        plan=args.plan_pin,
        code={p.name: audit.digest(p) for p in Path(__file__).parent.glob("*.py")},
        threads=cv.getNumThreads(),
    )
    rows = {r["id"]: r for r in info["rows"]}
    recipes = info["recipes"]
    for p in recipes:
        if p["group"] not in ("native", "augmented"):
            require(p["group"] in ("diagnostic", "edit"))
            continue
        fields = {"split", "source", "group", "checksum"}
        if p["group"] == "augmented":
            require(p["split"] == "train")
            fields.add("seed")
        r = rows[p["source"]]
        require(set(p) == fields and r["split"] == p["split"] and not r.get("parents"))
    for row in rows.values():
        if row["split"] == "tune" or args.command == "pack":
            family_pack.read(
                Path(info["pack"]) / (row["id"] + ".png"), row["sha256"], 64 * MB
            )
    if args.command == "qa":
        return info, lock, {}
    require(sum(p["group"] == "augmented" for p in recipes) == 2000)
    require(
        set(p["source"] for p in recipes if p["group"] == "native")
        == {k for k, r in rows.items() if not r.get("parents")}
    )
    require(audit.digest(args.detector, 40 * MB) == hazards.SHA)
    lock.update(detector=hazards.SHA, fit=args.fit_pin, model=args.pin)
    fast = getattr(args, "fast_hazard", None)
    if fast is not None:
        h_model, h_path, h_pin = fast
        require(audit.digest(h_path, 40 * MB) == h_pin)
        lock["fast_hazard"] = {"model": h_model, "sha256": h_pin}
    if getattr(args, "lazy_hazard", False):
        lock["lazy_hazard"] = True
    if getattr(args, "floor_v2", False):
        lock["floor_v2"] = True
    family_pack.directory(args.model, True)
    old = target_compare.checkpoint(args.model, args.pin)
    require(old and old.thresholds == floor_policy.THRESHOLDS)
    arms = dict(fixed15=None, fixed23=old)
    for size in generate_family.SIZES:
        model = train_family.load(args.fit, args.fit_pin, size)
        arms[f"family{size}_tune"] = model
        arms[f"family{size}_common"] = dm.Model(model.forests, floor_policy.THRESHOLDS)
    require(
        json.loads(family_pack.read(args.fit / "run.json", args.fit_pin))["plan"]
        == args.plan_pin
    )
    arms["grid_off"] = arms["grid_on"] = arms["family2000_tune"]
    return info, lock, arms


def run(args):
    paths = [audit.checked(v) for v in vars(args).values() if isinstance(v, Path)]
    out = audit.checked(args.out)
    require(paths.count(out) == 1)
    require(not any(p in out.parents for p in paths))
    with audit.output(out) as root:
        info, lock, arms = inputs(args)
        if args.command == "pack":
            n = sum(
                p["group"] == "native" and p["split"] == "train"
                for p in info["recipes"]
            )
            for size, model in fresh_match.procedural(
                n, args.plan, args.plan_pin, info
            ):
                arms[f"procedural{size}_tune"] = model
                arms[f"procedural{size}_common"] = dm.Model(
                    model.forests, floor_policy.THRESHOLDS
                )
        thresholds = {k: m.thresholds if m else (0.60,) for k, m in arms.items()}
        settings = dict(lock, thresholds=thresholds)
        real = None
        if detector_runs(args):
            detectors, real = fresh_real.load(args.detector_run)
            arms = {**arms, **detectors}
            pins = {name: pin for name, _, pin in args.detector_run}
            settings.update(detector_runs=pins, real=real)
        settings_pin = family_pack.save_manifest(root / "settings.json", settings)
        if args.command == "qa":
            result = fresh_pack.qa(root, args.plan, args.plan_pin)
        elif args.command == "pack":
            result = fresh_pack.run(args, info, arms)
        else:
            result = fresh_replay.run(root, args, arms, real)
        require(inputs(args)[1] == lock)
        if real is not None:
            # Reload every detector to verify its pin after the run.
            again = fresh_real.load(args.detector_run)[1]
            require(
                {k: v["status"] for k, v in again.items()}
                == {k: v["status"] for k, v in real.items()}
            )
        family_pack.read(root / "settings.json", settings_pin)
        excluded = Counter(
            p["split"]
            for p in info["recipes"]
            if p["group"] == "diagnostic" and p["phase"] == "far" and not p["twin"]
        )
        result.update(
            version=VERSION,
            command=args.command,
            motion_authorized=False,
            thresholds=thresholds,
            excluded_tracks=excluded,
        )
        family_pack.save_manifest(root / "aggregate.json", result)
        audit.seal(root)
    return dict(version=VERSION, command=args.command, complete=True)


def main():
    parser = audit.Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("qa", "pack", "source"):
        sub = commands.add_parser(name)
        for key in ("plan", "plan-pin", "out"):
            sub.add_argument(
                "--" + key, type=str if key == "plan-pin" else Path, required=True
            )
        if name == "qa":
            continue
        for key in ("model", "pin", "detector", "fit", "fit-pin"):
            sub.add_argument(
                "--" + key, type=str if key.endswith("pin") else Path, required=True
            )
        if name == "source":
            for key in (
                "audit",
                "inputs",
                "audit-inputs",
                "prefix-labels",
                "return-labels",
            ):
                sub.add_argument(
                    "--" + key, type=Path, required=key in ("audit", "inputs")
                )
            sub.add_argument(
                "--detector-run",
                type=fresh_real.spec,
                action="append",
                metavar="NAME=PATH:PIN",
                help="real-1 arm: " + ", ".join(fresh_real.NAMES),
            )
            sub.add_argument(
                "--lazy-hazard",
                action="store_true",
                help="v2: run candidate detector first and skip hazard/floor checks on empty ticks",
            )
            sub.add_argument(
                "--floor-v2",
                action="store_true",
                help="v2: use target-masked, plane-normalized floor geometry_v2",
            )
            sub.add_argument(
                "--fast-hazard",
                type=fresh_real.fast_hazard_spec,
                default=None,
                metavar="MODEL=PATH:PIN",
                help="v2: optional pinned 416px hazard detector ("
                + ", ".join(fresh_real.HAZARD_MODELS)
                + ")",
            )
    return run(parser.parse_args())


if __name__ == "__main__":
    audit.cli(main)
