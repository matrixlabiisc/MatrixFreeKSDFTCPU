#!/bin/bash
#SBATCH --job-name=CPUMF               # Job name
#SBATCH --ntasks-per-node=48
#SBATCH --nodes=1
##SBATCH --nodelist=node2
#SBATCH --time=00:10:00                # Time limit hrs:min:sec
#SBATCH -o slurm.out
##SBATCH --gres=gpu:1
##SBATCH --exclusive
##SBATCH --dependency=singleton

echo "Number of Nodes Allocated      = $SLURM_JOB_NUM_NODES"
echo "Number of Tasks Allocated      = $SLURM_NPROCS"
echo "Number of Cores/Task Allocated = $SLURM_CPUS_PER_TASK"

module load spack
. /shared/spack/share/spack/setup-env.sh

module load cuda/12.6 openmpi/gcc13cuda126 modulefiles/compiler-rt/2025.0.4 modulefiles/tbb/2022.0 modulefiles/mkl/2025.0

# export OMP_NUM_THREADS=1
# export DEAL_II_NUM_THREADS=1
# export OMPI_MCA_btl=^openib
# export OMPI_MCA_pml=ucx
# export OMPI_MCA_coll_hcoll_enable=0
# export UCX_NET_DEVICES=mlx5_0:1
# export UCX_LOG_LEVEL=error

cd /home/gourab/matrixFreePR/runN2

FeOrder=7
Quad=$((FeOrder+3))
Vec=256
batchSize=16
Approach=CM
Mesh=Hanging
XC=GGA
Nodes=1
TaskperNode=48
Tasks=$((Nodes*TaskperNode))

mpirun -n $SLURM_NPROCS --mca btl ^openib /home/gourab/matrixFreePR/build/release/real/dftfe parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > test_"$Approach".txt #benchmarks/HX_JPDC_"$XC"_"$Approach"_"$Mesh"_poly"$FeOrder"_q"$Quad"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".txt # test_"$Approach".txt

# /apps/arm/bin/ddt --offline --output=test"$Approach".html --debug mpirun -n $SLURM_NPROCS --mca btl ^openib /home/gourab/matrixFreePR/build/release/real/dftfe parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > test_HX_"$XC"_"$Approach"_"$Mesh"_vec"$Vec"_n"$Tasks".txt

# ncu -f -o profile_Fe"$FeOrder" --profile-from-start off --target-processes all --set full mpirun -n "$SLURM_NPROCS" --mca btl ^openib /home/gourab/matrixFree/build/release/real/dftfe parameterFile_"$Mesh"_"$Approach"_poly"$FeOrder"_vec"$Vec"_n"$TaskperNode".prm > test_"$Approach".txt

# mpirun -n "$SLURM_NPROCS" --mca btl ^openib /home/gourab/matrixFree/build/release/real/dftfe parameterFile_"$Mesh"_"$Approach"_poly"$FeOrder"_vec"$Vec"_n"$TaskperNode".prm > HX_q"$Quad"_"$Mesh"_FP64Comm_"$Approach"_poly"$FeOrder"_vec"$Vec"_gpu"$Tasks"_noOverlap.txt

# mpirun -n "$SLURM_NPROCS" --mca btl ^openib "./wrapMatrix.sh" "$FeOrder" "$Vec" "$Approach" "$Nodes" "$Mesh" "$TaskperNode"
