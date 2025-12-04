#!/bin/bash
#PJM -L node=20
#PJM -L rscgrp=small
#PJM -L elapse=00:10:00
#PJM --mpi max-proc-per-node=4
#PJM -g hp240360
#PJM -x PJM_LLIO_GFSCACHE=/vol0004:/vol0006

export PLE_MPI_STD_EMPTYFILE=off
export PARALLEL=1
export OMP_NUM_THREADS=$PARALLEL
export DFTFE_NUM_THREADS=$PARALLEL
export DEAL_II_NUM_THREADS=1
#export ELPA_DEFAULT_omp_threads=1
export OMP_PROC_BIND=spread
export OMP_PLACES=threads

cd /vol0601/data/hp240360/gourab/runAl

FeOrder=7
Quad=$((FeOrder))
Vec=64
batchSize=16
Approach=MF
XC=GGA-PBE
pseudo=true
Nodes=20
TaskperNode=4
Atoms=16
Tasks=$((Nodes*TaskperNode))

mpiexec -stdout-proc ./benchmarks/chebyAl_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_RCHFSI_chebFilFP64_rrFP64_real_n"$Tasks".txt /vol0601/data/hp240360/dftfeFugaku/gourab/dftfe_matrixFreeDev/install/real/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

# mpiexec -stdout-proc ./benchmarks/HXAl_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_T1_FP64_real_n"$Tasks".txt /vol0601/data/hp240360/dftfeFugaku/gourab/dftfe_matrixFreeDev/install/real/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
