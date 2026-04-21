#!/bin/bash
echo "Testing: ./benchmark full seq 10 10 10"
echo "argc should be 6: argv[0]=benchmark, argv[1]=full, argv[2]=seq, argv[3]=10, argv[4]=10, argv[5]=10"
timeout 3 ./benchmark full seq 10 10 10 2>&1 | head -10 || echo "CRASH"
