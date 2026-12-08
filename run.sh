#!/usr/bin/env bash
set -e
python3 generate_data.py --count 200 --size 256
nvcc -std=c++17 main.cu -o image_processor.exe -lcudart -lcuda
echo '' > results.txt
./image_processor.exe -i input -o output -n 200 -t 256 >> results.txt
cat results.txt
