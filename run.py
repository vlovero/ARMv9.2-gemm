import os
import subprocess
from argparse import ArgumentParser
from time import sleep

CMD_STR = "clang++ -std=c++20 arm_dgemm/bench_{PREC}gemm.cpp -o arm_dgemm/bench_{PREC}gemm -march=armv9.2-a+sme+sme-f64f64+nosve -O3 -I/Users/vincentlovero/Documents/twat/build/include -L/Users/vincentlovero/Documents/twat/build/lib -lbenchmark -framework Accelerate  -L/opt/homebrew/opt/libomp/lib -lomp -Xclang -fopenmp -DPROGRAM_MODE={MODE} -lcaliper"

def main():
    parser = ArgumentParser()
    parser.add_argument("precision")
    parser.add_argument("mode", type=int)
    parser.add_argument("--filter", default="NN/1000/")
    parser.add_argument("-c", "--compile", action="store_true", default=False)
    args = parser.parse_args()

    env = dict(os.environ)
    if args.compile:
        cmd = CMD_STR.format(PREC=args.precision, MODE=args.mode).split()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) as process:
            for line in process.stdout:
                print(line, end="")
            for line in process.stderr:
                print(line, end="")
        
        sleep(1e-2)
    
    cmd = [f"./arm_dgemm/bench_{args.precision}gemm", f"--benchmark_filter={args.filter}"]
    print(f"running: {' '.join(cmd)}")
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) as process:
        for line in process.stdout:
            print(line, end="")
        for line in process.stderr:
            print(line, end="")        

if __name__ == "__main__":
    main()
