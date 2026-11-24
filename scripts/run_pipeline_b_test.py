"""
Run Pipeline B on the curated test images and print full results.
No training, no modification — inference only.
"""

import sys, os, time, json
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app" / "utils"))
from pipeline_b import load_pipeline_b, process_frame

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "app" / "test_images"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

P = lambda *a, **kw: print(*a, **kw, flush=True)


def main():
    P("=" * 70)
    P("Pipeline B — Real Frame Inference Test")
    P("=" * 70)

    # Load components
    P("\nLoading components...")
    t0 = time.time()
    components = load_pipeline_b()
    P(f"All components loaded in {time.time()-t0:.1f}s\n")

    for line in components["report"]:
        P(line)

    # Collect test images
    images = sorted(TEST_DIR.glob("*.jpg"))
    if not images:
        P("ERROR: no test images found")
        return

    P(f"\n{'='*70}")
    P(f"Running {len(images)} test images through Pipeline B")
    P(f"{'='*70}")

    all_results = []

    for img_path in images:
        name = img_path.name
        frame = cv2.imread(str(img_path))
        if frame is None:
            P(f"\n  [{name}] ERROR: could not read image")
            continue

        h, w = frame.shape[:2]
        P(f"\n{'─'*70}")
        P(f"  IMAGE: {name}  ({w}x{h})")
        P(f"{'─'*70}")

        t1 = time.time()
        confirmed, suppressed = process_frame(components, frame)
        elapsed = time.time() - t1

        P(f"  Inference time: {elapsed*1000:.0f}ms")
        P(f"  YOLO detections -> ValCNN: {len(confirmed) + suppressed} total")
        P(f"  Suppressed by ValCNN (score < 0.5): {suppressed}")
        P(f"  Confirmed drones: {len(confirmed)}")

        img_result = {
            "image": name,
            "size": f"{w}x{h}",
            "inference_ms": round(elapsed * 1000),
            "total_detections": len(confirmed) + suppressed,
            "suppressed": suppressed,
            "confirmed": len(confirmed),
            "drones": [],
        }

        for i, drone in enumerate(confirmed):
            box = drone["box"]
            P(f"\n  DRONE #{i+1}:")
            P(f"    Box:         ({box['x1']},{box['y1']}) -> ({box['x2']},{box['y2']})")
            P(f"    Det conf:    {drone['det_confidence']:.4f}")
            P(f"    Val score:   {drone['val_score']:.4f}")
            P(f"    Type:        {drone['type']}  (conf={drone['type_confidence']:.4f})")
            P(f"    Type probs:  FW={drone['type_probs']['fixed_wing']:.4f}  "
              f"RW={drone['type_probs']['rotary_wing']:.4f}  "
              f"UNK={drone['type_probs']['unknown']:.4f}")
            P(f"    Threat:      {drone['threat_level']}  (score={drone['threat_score']:.4f})")
            tf = drone["threat_factors"]
            P(f"    Factors:     type={tf['type_score']}  prox={tf['proximity']}  "
              f"move={tf['movement']}  base={tf['base_score']}  final={tf['final_score']}")

            img_result["drones"].append(drone)

        if not confirmed:
            if suppressed > 0:
                P(f"\n  -> All detections suppressed by ValCNN (bird/FP gate)")
            else:
                P(f"\n  -> No YOLO detections")

        all_results.append(img_result)

    # Summary table
    P(f"\n\n{'='*70}")
    P(f"SUMMARY TABLE")
    P(f"{'='*70}")
    P(f"{'Image':<28s} {'Det':>4s} {'Supp':>5s} {'Conf':>5s} {'Type':<14s} {'Threat':<8s} {'Score':>6s}")
    P(f"{'─'*28} {'─'*4} {'─'*5} {'─'*5} {'─'*14} {'─'*8} {'─'*6}")

    for r in all_results:
        if r["confirmed"] == 0:
            P(f"{r['image']:<28s} {r['total_detections']:>4d} {r['suppressed']:>5d} {r['confirmed']:>5d} "
              f"{'—':<14s} {'—':<8s} {'—':>6s}")
        else:
            for j, d in enumerate(r["drones"]):
                label = r["image"] if j == 0 else ""
                det = r["total_detections"] if j == 0 else ""
                sup = r["suppressed"] if j == 0 else ""
                conf = r["confirmed"] if j == 0 else ""
                P(f"{label:<28s} {str(det):>4s} {str(sup):>5s} {str(conf):>5s} "
                  f"{d['type']:<14s} {d['threat_level']:<8s} {d['threat_score']:>6.4f}")

    # Save JSON
    json_path = OUTPUT_DIR / "pipeline_b_test_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    P(f"\nSaved: {json_path}")


if __name__ == "__main__":
    main()
