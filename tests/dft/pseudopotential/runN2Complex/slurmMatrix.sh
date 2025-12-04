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

# Working MFpr
# spack load gcc@11.3.0 cuda@11.7.0 boost@1.76.0 intel-oneapi-mkl%gcc@11.3.0 /n6ciet4 cmake%gcc@11.3.0 gmake%gcc@11.3.0 ninja openmpi%gcc@11.3.0 numactl@2.0.14%gcc@11.3.0

# ChebFil
spack load gcc@11.3.0 cuda@11.7.0 boost@1.76.0 intel-oneapi-mkl@2022.1.0 cmake%gcc@11.3.0 gmake%gcc@11.3.0 ninja openmpi%gcc@11.3.0 p4est ^openmpi

# export OMP_NUM_THREADS=1
# export DEAL_II_NUM_THREADS=1
# export OMPI_MCA_btl=^openib
# export OMPI_MCA_pml=ucx
# export OMPI_MCA_coll_hcoll_enable=0
# export UCX_NET_DEVICES=mlx5_0:1

cd /home/gourab/matrixFreePR/runN2Complex

FeOrder=7
Quad=$((FeOrder+3))
Vec=256
batchSize=8
Approach=CM
Mesh=Hanging
XC=GGA
Nodes=1
TaskperNode=48
Tasks=$((Nodes*TaskperNode))

mpirun -n $SLURM_NPROCS --mca btl ^openib /home/gourab/matrixFreePR/build/release/complex/dftfe parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > testComplex_"$Approach".txt # benchmarks/HX_JPDC_"$XC"_"$Approach"_"$Mesh"_poly"$FeOrder"_q"$Quad"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".txt

# /apps/arm/bin/ddt --offline --output=test"$Approach".html --debug mpirun -n $SLURM_NPROCS --mca btl ^openib /home/gourab/matrixFreePR/build/release/complex/dftfe parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > testComplex_"$Approach".txt #test_HX_"$XC"_"$Approach"_"$Mesh"_vec"$Vec"_n"$Tasks".txt

# ncu -f -o profile_Fe"$FeOrder" --profile-from-start off --target-processes all --set full mpirun -n "$SLURM_NPROCS" --mca btl ^openib /home/gourab/matrixFree/build/release/real/dftfe parameterFile_"$Mesh"_"$Approach"_poly"$FeOrder"_vec"$Vec"_n"$TaskperNode".prm > test_"$Approach".txt

# mpirun -n "$SLURM_NPROCS" --mca btl ^openib /home/gourab/matrixFree/build/release/real/dftfe parameterFile_"$Mesh"_"$Approach"_poly"$FeOrder"_vec"$Vec"_n"$TaskperNode".prm > HX_q"$Quad"_"$Mesh"_FP64Comm_"$Approach"_poly"$FeOrder"_vec"$Vec"_gpu"$Tasks"_noOverlap.txt

# mpirun -n "$SLURM_NPROCS" --mca btl ^openib "./wrapMatrix.sh" "$FeOrder" "$Vec" "$Approach" "$Nodes" "$Mesh" "$TaskperNode"
