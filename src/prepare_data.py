import json, os, random

RANDOM_SEED = 1337
random.seed(RANDOM_SEED)

COLORS = ["red", "blue", "green"]
SHAPES = ["square", "circle", "triangle"]
SIZES = ["small", "medium", "large"]

def latent_label(color, shape, size):
    return int((shape == "square" and color == "red") or (size == "large"))

def sample_record(dist):
    color = random.choices(COLORS, weights=dist["color"])[0]
    shape = random.choices(SHAPES, weights=dist["shape"])[0]
    size  = random.choices(SIZES,  weights=dist["size"])[0]
    y = latent_label(color, shape, size)
    return {"color": color, "shape": shape, "size": size, "label": y}

def gen_split(n, dist):
    return [sample_record(dist) for _ in range(n)]

def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

def main():
    os.makedirs("data", exist_ok=True)

    id_dist = {
        "color": [0.4, 0.35, 0.25],
        "shape": [0.4, 0.35, 0.25],
        "size":  [0.3, 0.5, 0.2],
    }

    ood_dist = {
        "color": [0.25, 0.45, 0.30],
        "shape": [0.30, 0.45, 0.25],
        "size":  [0.45, 0.45, 0.10],
    }

    train = gen_split(1000, id_dist)
    test_id = gen_split(400, id_dist)
    test_ood = gen_split(400, ood_dist)

    write_jsonl("data/train.jsonl", train)
    write_jsonl("data/test_id.jsonl", test_id)
    write_jsonl("data/test_ood.jsonl", test_ood)

    print("Wrote data/train.jsonl, data/test_id.jsonl, data/test_ood.jsonl")

if __name__ == "__main__":
    main()
