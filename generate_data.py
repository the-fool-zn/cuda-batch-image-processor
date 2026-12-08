import argparse, os, random, math
p = argparse.ArgumentParser(); p.add_argument("--count", type=int, default=200); p.add_argument("--size", type=int, default=256)
a = p.parse_args(); os.makedirs("input", exist_ok=True); random.seed(42)
for idx in range(a.count):
    w=h=a.size; data=bytearray(w*h)
    cx, cy = random.randint(40,200), random.randint(40,200); r = random.randint(20,70)
    for y in range(h):
        for x in range(w):
            v = (x*3 + y*2 + idx*7) % 256
            d = math.sqrt((x-cx)**2 + (y-cy)**2)
            if abs(d-r) < 3: v = 255
            if random.random() < 0.02: v = random.randint(0,255)
            data[y*w+x]=v
    with open(f"input/img_{idx:03d}.pgm","wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode()); f.write(data)
print(f"Generated {a.count} images in input/")
