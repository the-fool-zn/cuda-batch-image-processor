IDIR=./
COMPILER=nvcc
COMPILER_FLAGS=-I$(IDIR) -I/usr/local/cuda/include -lcudart -lcuda --std c++17
.PHONY: clean build run
build: *.cu
	$(COMPILER) $(COMPILER_FLAGS) *.cu -o image_processor.exe
clean:
	rm -f image_processor.exe
run:
	./image_processor.exe $(ARGS)
all: clean build run
