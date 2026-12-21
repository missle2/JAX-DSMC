for c in 2 4 6 8; do timeout 250 python3 scratch/fitgate/sparse3d_operator.py sphere_f2 $c - 200 2>&1 | grep -v -i warn; done
