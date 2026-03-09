cmake .. -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-march=armv8-a+sve -I/usr/include/openblas -I/usr/include/lapacke" \
  -DCMAKE_CXX_FLAGS="-march=armv8-a+sve -I/usr/include/openblas -I/usr/include/lapacke" \
  -DLAPACKELIB=lapacke \
  -DLAPACKE_LIBRARY=/usr/lib64/liblapacke.so \
  -DLAPACK_LIBRARY=/usr/lib64/liblapack.so \
  -DBLAS_LIBRARY=/usr/lib64/libopenblas.so \
  > build.log 2>&1 && make -j >> build.log 2>&1