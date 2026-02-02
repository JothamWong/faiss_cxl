# Notes

Checking feasibility of offloading vector store faiss.

https://github.com/facebookresearch/faiss/blob/main/tutorial/cpp/1-Flat.cpp

The example code is the flat example which just constructs the entire db into mem.

Need to build faiss.
I built faiss with intel mkl.

I observe a slight performance win with pmem.