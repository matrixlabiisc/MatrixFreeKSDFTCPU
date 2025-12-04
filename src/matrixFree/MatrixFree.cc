// ---------------------------------------------------------------------
//
// Copyright (c) 2017-2022 The Regents of the University of Michigan and DFT-FE
// authors.
//
// This file is part of the DFT-FE code.
//
// The DFT-FE code is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version.
// The full text of the license can be found in the file LICENSE at
// the top level of the DFT-FE distribution.
//
// ---------------------------------------------------------------------
//
// @author Gourab Panigrahi
//

#include <MatrixFree.h>

namespace dftfe
{
  void
  meanAndStdDevMF(const std::vector<double> &v, double &mean, double &stddev)
  {
    unsigned int offset = 0.05 * v.size();

    double sum = std::accumulate(v.begin() + offset, v.end(), 0.0);
    mean       = sum / (v.size() - offset);
    std::vector<double> diff(v.size() - offset);
    std::transform(v.begin() + offset, v.end(), diff.begin(), [mean](double x) {
      return x - mean;
    });
    double sq_sum =
      std::inner_product(diff.begin(), diff.end(), diff.begin(), 0.0);
    stddev = (v.size() == 1) ? 0. : std::sqrt(sq_sum / (v.size() - offset - 1));
  }

  double
  getTimeMF()
  {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
  }

  template <typename T,
            unsigned int m,
            unsigned int n,
            unsigned int k,
            unsigned int batchCount,
            bool         add,
            bool         trans>
  inline void
  matMulShapeEO(
    const dftfe::VectorizedArray<T,
                                 (std::is_same_v<T, double>) ?
                                   dftfe_vectorization_width :
                                   dftfe_vectorization_width_fp32>
      *__restrict__ A,
    const T *__restrict__ B,
    dftfe::VectorizedArray<T,
                           (std::is_same_v<T, double>) ?
                             dftfe_vectorization_width :
                             dftfe_vectorization_width_fp32> *__restrict__ C)
  {
    constexpr unsigned int ko = k / 2;
    constexpr unsigned int ke = k % 2 == 1 ? ko + 1 : ko;
    constexpr unsigned int no = n / 2;
    constexpr unsigned int ne = n % 2 == 1 ? no + 1 : no;

    constexpr unsigned int width = (std::is_same_v<T, double>) ?
                                     dftfe_vectorization_width :
                                     dftfe_vectorization_width_fp32;

    for (unsigned int b = 0; b < batchCount; b++)
      for (unsigned int i = 0; i < m; i++)
        {
          dftfe::VectorizedArray<T, width> tempAe[ke], tempAo[ko];

          for (unsigned int q = 0; q < ko; q++)
            {
              tempAe[q] =
                A[i + q * m + b * m * k] + A[i + (k - 1 - q) * m + b * m * k];
              tempAo[q] =
                A[i + q * m + b * m * k] - A[i + (k - 1 - q) * m + b * m * k];
            }

          if (k % 2 == 1)
            tempAe[ko] = A[i + ko * m + b * m * k];

          for (unsigned int j = 0; j < no; j++)
            {
              dftfe::VectorizedArray<T, width> tempCe, tempCo;

              if (trans)
                tempCe = tempAe[0] * B[j];
              else
                tempCe = tempAe[0] * B[j * ke];

              for (unsigned int q = 1; q < ke; q++)
                {
                  if (trans)
                    tempCe += tempAe[q] * B[j + q * ne];
                  else
                    tempCe += tempAe[q] * B[q + j * ke];
                }

              if (trans)
                tempCo = tempAo[0] * B[j + ke * ne];
              else
                tempCo = tempAo[0] * B[j * ko + ke * ne];

              for (unsigned int q = 1; q < ko; q++)
                {
                  if (trans)
                    tempCo += tempAo[q] * B[j + q * no + ke * ne];
                  else
                    tempCo += tempAo[q] * B[q + j * ko + ke * ne];
                }

              if (add)
                {
                  C[i + j * m + b * m * n] += tempCe + tempCo;
                  C[i + (n - 1 - j) * m + b * m * n] += tempCe - tempCo;
                }
              else
                {
                  C[i + j * m + b * m * n]           = tempCe + tempCo;
                  C[i + (n - 1 - j) * m + b * m * n] = tempCe - tempCo;
                }
            }

          if (n % 2 == 1)
            {
              if (add)
                {
                  if (trans)
                    C[i + no * m + b * m * n] += tempAe[0] * B[no];
                  else
                    C[i + no * m + b * m * n] += tempAe[0] * B[no * ke];
                }
              else
                {
                  if (trans)
                    C[i + no * m + b * m * n] = tempAe[0] * B[no];
                  else
                    C[i + no * m + b * m * n] = tempAe[0] * B[no * ke];
                }

              for (unsigned int q = 1; q < ke; q++)
                {
                  if (trans)
                    C[i + no * m + b * m * n] += tempAe[q] * B[no + q * ne];
                  else
                    C[i + no * m + b * m * n] += tempAe[q] * B[q + no * ke];
                }
            }
        }
  }


  template <typename T,
            unsigned int m,
            unsigned int n,
            unsigned int k,
            unsigned int batchCount,
            bool         add,
            bool         trans>
  inline void
  matMulGradEO(
    const dftfe::VectorizedArray<T,
                                 (std::is_same_v<T, double>) ?
                                   dftfe_vectorization_width :
                                   dftfe_vectorization_width_fp32>
      *__restrict__ A,
    const T *__restrict__ B,
    dftfe::VectorizedArray<T,
                           (std::is_same_v<T, double>) ?
                             dftfe_vectorization_width :
                             dftfe_vectorization_width_fp32> *__restrict__ C)
  {
    constexpr unsigned int ko = k / 2;
    constexpr unsigned int ke = k % 2 == 1 ? ko + 1 : ko;
    constexpr unsigned int no = n / 2;
    constexpr unsigned int ne = n % 2 == 1 ? no + 1 : no;

    constexpr unsigned int width = (std::is_same_v<T, double>) ?
                                     dftfe_vectorization_width :
                                     dftfe_vectorization_width_fp32;

    for (unsigned int b = 0; b < batchCount; b++)
      for (unsigned int i = 0; i < m; i++)
        {
          dftfe::VectorizedArray<T, width> tempAe[ke], tempAo[ko];

          for (unsigned int q = 0; q < ko; q++)
            {
              tempAe[q] =
                A[i + q * m + b * m * k] + A[i + (k - 1 - q) * m + b * m * k];
              tempAo[q] =
                A[i + q * m + b * m * k] - A[i + (k - 1 - q) * m + b * m * k];
            }

          if (k % 2 == 1)
            tempAe[ko] = A[i + ko * m + b * m * k];

          for (unsigned int j = 0; j < no; j++)
            {
              dftfe::VectorizedArray<T, width> tempCe, tempCo;

              if (trans)
                tempCe = tempAe[0] * B[j];
              else
                tempCe = tempAe[0] * B[j * ke + ko * ne];

              for (unsigned int q = 1; q < ke; q++)
                {
                  if (trans)
                    tempCe += tempAe[q] * B[j + q * no];
                  else
                    tempCe += tempAe[q] * B[q + j * ke + ko * ne];
                }

              if (trans)
                tempCo = tempAo[0] * B[j + ke * no];
              else
                tempCo = tempAo[0] * B[j * ko];

              for (unsigned int q = 1; q < ko; q++)
                {
                  if (trans)
                    tempCo += tempAo[q] * B[j + q * ne + ke * no];
                  else
                    tempCo += tempAo[q] * B[q + j * ko];
                }

              if (add)
                {
                  C[i + j * m + b * m * n] += tempCe + tempCo;
                  C[i + (n - 1 - j) * m + b * m * n] += tempCo - tempCe;
                }
              else
                {
                  C[i + j * m + b * m * n]           = tempCe + tempCo;
                  C[i + (n - 1 - j) * m + b * m * n] = tempCo - tempCe;
                }
            }

          if (n % 2 == 1)
            {
              if (add)
                {
                  if (trans)
                    C[i + no * m + b * m * n] += tempAo[0] * B[no + ke * no];
                  else
                    C[i + no * m + b * m * n] += tempAo[0] * B[no * ko];
                }
              else
                {
                  if (trans)
                    C[i + no * m + b * m * n] = tempAo[0] * B[no + ke * no];
                  else
                    C[i + no * m + b * m * n] = tempAo[0] * B[no * ko];
                }

              for (unsigned int q = 1; q < ko; q++)
                {
                  if (trans)
                    C[i + no * m + b * m * n] +=
                      tempAo[q] * B[no + q * ne + ke * no];
                  else
                    C[i + no * m + b * m * n] += tempAo[q] * B[q + no * ko];
                }
            }
        }
  }


  template <typename T,
            unsigned int m,
            unsigned int n,
            unsigned int k,
            unsigned int batchCount,
            bool         trans>
  inline void
  matMulGradEO(
    const dftfe::VectorizedArray<T,
                                 (std::is_same_v<T, double>) ?
                                   dftfe_vectorization_width :
                                   dftfe_vectorization_width_fp32>
      *__restrict__ A,
    const T *__restrict__ B,
    dftfe::VectorizedArray<T,
                           (std::is_same_v<T, double>) ?
                             dftfe_vectorization_width :
                             dftfe_vectorization_width_fp32> *__restrict__ C,
    const T *__restrict__ coeffs)
  {
    constexpr unsigned int ko = k / 2;
    constexpr unsigned int ke = k % 2 == 1 ? ko + 1 : ko;
    constexpr unsigned int no = n / 2;
    constexpr unsigned int ne = n % 2 == 1 ? no + 1 : no;

    constexpr unsigned int width = (std::is_same_v<T, double>) ?
                                     dftfe_vectorization_width :
                                     dftfe_vectorization_width_fp32;

    for (unsigned int b = 0; b < batchCount; b++)
      for (unsigned int i = 0; i < m; i++)
        {
          dftfe::VectorizedArray<T, width> tempAe[ke], tempAo[ko];

          for (unsigned int q = 0; q < ko; q++)
            {
              tempAe[q] =
                A[i + q * m + b * m * k] + A[i + (k - 1 - q) * m + b * m * k];
              tempAo[q] =
                A[i + q * m + b * m * k] - A[i + (k - 1 - q) * m + b * m * k];
            }

          if (k % 2 == 1)
            tempAe[ko] = A[i + ko * m + b * m * k];

          for (unsigned int j = 0; j < no; j++)
            {
              dftfe::VectorizedArray<T, width> tempCe, tempCo;

              if (trans)
                tempCe = tempAe[0] * B[j];
              else
                tempCe = tempAe[0] * B[j * ke + ko * ne];

              for (unsigned int q = 1; q < ke; q++)
                {
                  if (trans)
                    tempCe += tempAe[q] * B[j + q * no];
                  else
                    tempCe += tempAe[q] * B[q + j * ke + ko * ne];
                }

              if (trans)
                tempCo = tempAo[0] * B[j + ke * no];
              else
                tempCo = tempAo[0] * B[j * ko];

              for (unsigned int q = 1; q < ko; q++)
                {
                  if (trans)
                    tempCo += tempAo[q] * B[j + q * ne + ke * no];
                  else
                    tempCo += tempAo[q] * B[q + j * ko];
                }

              C[i + j * m + b * m * n] =
                C[i + j * m + b * m * n] * coeffs[j + b * n] + tempCe + tempCo;

              C[i + (n - 1 - j) * m + b * m * n] =
                C[i + (n - 1 - j) * m + b * m * n] *
                  coeffs[(n - 1 - j) + b * n] +
                tempCo - tempCe;
            }

          if (n % 2 == 1)
            {
              if (trans)
                C[i + no * m + b * m * n] =
                  C[i + no * m + b * m * n] * coeffs[no + b * n] +
                  tempAo[0] * B[no + ke * no];
              else
                C[i + no * m + b * m * n] =
                  C[i + no * m + b * m * n] * coeffs[no + b * n] +
                  tempAo[0] * B[no * ko];

              for (unsigned int q = 1; q < ko; q++)
                {
                  if (trans)
                    C[i + no * m + b * m * n] +=
                      tempAo[q] * B[no + q * ne + ke * no];
                  else
                    C[i + no * m + b * m * n] += tempAo[q] * B[q + no * ko];
                }
            }
        }
  }


  template <typename T,
            unsigned int m,
            unsigned int n,
            unsigned int k,
            unsigned int batchCount,
            bool         add,
            bool         trans>
  inline void
  matMul(
    const dftfe::VectorizedArray<T,
                                 (std::is_same_v<T, double>) ?
                                   dftfe_vectorization_width :
                                   dftfe_vectorization_width_fp32>
      *__restrict__ A,
    const T *__restrict__ B,
    dftfe::VectorizedArray<T,
                           (std::is_same_v<T, double>) ?
                             dftfe_vectorization_width :
                             dftfe_vectorization_width_fp32> *__restrict__ C)
  {
    constexpr unsigned int width = (std::is_same_v<T, double>) ?
                                     dftfe_vectorization_width :
                                     dftfe_vectorization_width_fp32;

    dftfe::VectorizedArray<T, width> tempA[k];
    dftfe::VectorizedArray<T, width> temp;

    for (unsigned int b = 0; b < batchCount; b++)
      for (unsigned int i = 0; i < m; i++)
        {
          for (unsigned int q = 0; q < k; q++)
            tempA[q] = A[i + q * m + b * m * k];

          for (unsigned int j = 0; j < n; j++)
            {
              temp = trans ? tempA[0] * B[j] : tempA[0] * B[j * k];

              for (unsigned int q = 1; q < k; q++)
                {
                  if (trans)
                    temp += tempA[q] * B[j + q * n];
                  else
                    temp += tempA[q] * B[q + j * k];
                }

              if (add)
                C[i + j * m + b * m * n] += temp;
              else
                C[i + j * m + b * m * n] = temp;
            }
        }
  }


  template <typename T,
            unsigned int m,
            unsigned int n,
            unsigned int k,
            unsigned int batchCount,
            bool         trans>
  inline void
  matMul(
    const dftfe::VectorizedArray<T,
                                 (std::is_same_v<T, double>) ?
                                   dftfe_vectorization_width :
                                   dftfe_vectorization_width_fp32>
      *__restrict__ A,
    const T *__restrict__ B,
    dftfe::VectorizedArray<T,
                           (std::is_same_v<T, double>) ?
                             dftfe_vectorization_width :
                             dftfe_vectorization_width_fp32> *__restrict__ C,
    const T *__restrict__ coeffs)
  {
    constexpr unsigned int width = (std::is_same_v<T, double>) ?
                                     dftfe_vectorization_width :
                                     dftfe_vectorization_width_fp32;

    dftfe::VectorizedArray<T, width> tempA[k];
    dftfe::VectorizedArray<T, width> temp;

    for (unsigned int b = 0; b < batchCount; b++)
      for (unsigned int i = 0; i < m; i++)
        {
          for (unsigned int q = 0; q < k; q++)
            tempA[q] = A[i + q * m + b * m * k];

          for (unsigned int j = 0; j < n; j++)
            {
              temp = trans ? tempA[0] * B[j] : tempA[0] * B[j * k];

              for (unsigned int q = 1; q < k; q++)
                {
                  if (trans)
                    temp += tempA[q] * B[j + q * n];
                  else
                    temp += tempA[q] * B[q + j * k];
                }

              unsigned int idx = i + j * m + b * m * n;
              C[idx]           = C[idx] * coeffs[i + j * m] + temp;
            }
        }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::
    MatrixFree(
      const MPI_Comm &mpi_comm,
      const bool      useDevice,
      std::shared_ptr<
        dftfe::basis::FEBasisOperations<dataTypes::number,
                                        double,
                                        dftfe::utils::MemorySpace::HOST>>
        basisOperationsPtrHost,
      std::shared_ptr<dftfe::linearAlgebra::BLASWrapper<memorySpace>>
        BLASWrapperPtr,
      std::shared_ptr<AtomicCenteredNonLocalOperator<DataType, memorySpace>>
        ONCVnonLocalOperator,
      std::shared_ptr<dftfe::oncvClass<dataTypes::number, memorySpace>>
                         oncvClassPtr,
      const bool         isLDA,
      const bool         isStiffness,
      const bool         isPseudopotential,
      const unsigned int nVectors)
    : mpi_communicator(mpi_comm)
    , n_mpi_processes(dealii::Utilities::MPI::n_mpi_processes(mpi_comm))
    , this_mpi_process(dealii::Utilities::MPI::this_mpi_process(mpi_comm))
    , pcout(std::cout,
            (dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0))
    , d_useDevice(useDevice)
    , d_basisOperationsPtrHost(basisOperationsPtrHost)
    , d_BLASWrapperPtr(BLASWrapperPtr)
    , d_ONCVnonLocalOperator(ONCVnonLocalOperator)
    , d_oncvClassPtr(oncvClassPtr)
    , d_isLDA(isLDA)
    , d_isStiffness(isStiffness)
    , d_isPseudopotential(isPseudopotential)
    , d_hasNonlocalComponents(
        isPseudopotential and
        (ONCVnonLocalOperator->getTotalNonLocalElementsInCurrentProcessor() >
         0))
    , d_isGammPoint(true)
    , d_nVectors(nVectors)
    , d_nBatch(nVectors / batchSize)
    , d_nDofsPerCell(nDofsPerDim * nDofsPerDim * nDofsPerDim)
    , d_nQuadsPerCell(nQuadPointsPerDim * nQuadPointsPerDim * nQuadPointsPerDim)
  {
    // Put a check for using GLL only with RCHFSI

    AssertThrow(
      batchSize % subBatchSize == 0,
      dealii::ExcMessage(
        "Set batchSize as multiple of subBatchSize for real and same as subBatchSize for complex\n"));

    AssertThrow(nVectors % batchSize == 0,
                dealii::ExcMessage(
                  "Set chebyWfcBlockSize as multiple of batchSize\n"));

    d_nOMPThreads = 1;
    if (const char *penv = std::getenv("DFTFE_NUM_THREADS"))
      {
        try
          {
            d_nOMPThreads = std::stoi(std::string(penv));
          }
        catch (...)
          {
            AssertThrow(
              false,
              dealii::ExcMessage(
                std::string(
                  "When specifying the <DFTFE_NUM_THREADS> environment "
                  "variable, it needs to be something that can be interpreted "
                  "as an integer. The text you have in the environment "
                  "variable is <") +
                penv + ">"));
          }

        AssertThrow(d_nOMPThreads > 0,
                    dealii::ExcMessage(
                      "When specifying the <DFTFE_NUM_THREADS> environment "
                      "variable, it needs to be a positive number."));
      }

    d_nOMPThreads =
      memorySpace == dftfe::utils::MemorySpace::DEVICE ? 1 : d_nOMPThreads;
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::init(const unsigned int quadratureID,
                                 const bool         isGL)
  {
    d_isGL = isGL;
    d_basisOperationsPtrHost->reinit(0, 0, quadratureID);
    d_matrixFreeDataPtr = &(d_basisOperationsPtrHost->matrixFreeData());

    auto dofInfo = d_matrixFreeDataPtr->get_dof_info(
      d_basisOperationsPtrHost->d_dofHandlerID);

    AssertThrow(subBatchSize == (std::is_same_v<T, double> ?
                                   dftfe_vectorization_width :
                                   dftfe_vectorization_width_fp32),
                dealii::ExcMessage(
                  "Set subBatchSize same as dftfe vectorization level\n"));

    d_operator = d_isStiffness ? 1 : (d_isLDA ? 2 : 3);

    auto shapeData =
      d_matrixFreeDataPtr
        ->get_shape_info(d_basisOperationsPtrHost->d_dofHandlerID, quadratureID)
        .get_shape_data();
    auto mappingData =
      d_matrixFreeDataPtr->get_mapping_info().cell_data[quadratureID];

    d_constraintMatrixPtr =
      (*(d_basisOperationsPtrHost
           ->d_constraintsVector))[d_basisOperationsPtrHost->d_dofHandlerID];

    // Initialize member variables
    d_nOwnedDofs    = d_basisOperationsPtrHost->nOwnedDofs();
    d_nRelaventDofs = d_basisOperationsPtrHost->nRelaventDofs();
    d_nCells        = d_basisOperationsPtrHost->nCells();
    d_nGhostDofs    = d_nRelaventDofs - d_nOwnedDofs;

    // Initialize XBlock and YBlock
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);
    const unsigned int XBlockSize =
      nSubBatch * d_nOwnedDofs * d_nBatch + nSubBatch * d_nGhostDofs * d_nBatch;

    if constexpr (memorySpace == dftfe::utils::MemorySpace::HOST)
      {
        XBlock.resize(XBlockSize, 0.0);
        YBlock.resize(XBlockSize, 0.0);
        tempBlock.resize(nSubBatch * d_nOwnedDofs * d_nBatch, 0.0);
        tempCellBlockNonLocal.resize(nSubBatch * d_nBatch * d_nDofsPerCell *
                                       d_nOMPThreads,
                                     0.0);

        unsigned int arraySize = nSubBatch * d_nQuadsPerCell;

        if (d_isComplex or !d_isLDA or !d_isGammPoint)
          {
            alignedVector.resize(arraySize * 5 * d_nOMPThreads);
            arrayV = alignedVector.data();
            arrayW = arrayV + arraySize;
          }
        else
          {
            alignedVector.resize(arraySize * 4 * d_nOMPThreads);
            arrayW = alignedVector.data();
          }

        arrayX = arrayW + arraySize;
        arrayY = arrayX + arraySize;
        arrayZ = arrayY + arraySize;
      }

    // Initialize shape and gradient functions
    std::array<double, nDofsPerDim * nQuadPointsPerDim>
      nodalShapeFunctionValuesAtQuadPoints;
    std::array<double, nQuadPointsPerDim * nQuadPointsPerDim>
      quadShapeFunctionGradientsAtQuadPoints;

    for (unsigned int iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
      quadratureWeights[iQuad] = shapeData.quadrature.weight(iQuad);

    for (unsigned int iDoF = 0; iDoF < nDofsPerDim; iDoF++)
      for (unsigned int iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
        nodalShapeFunctionValuesAtQuadPoints[iQuad + iDoF * nQuadPointsPerDim] =

#if (DEAL_II_VERSION_MAJOR >= 9 && DEAL_II_VERSION_MINOR >= 6)
          shapeData.shape_values[iQuad + iDoF * nQuadPointsPerDim] *
          ((d_isLDA and d_isGammPoint) ?
             std::sqrt(shapeData.quadrature.weight(iQuad)) :
             1);
#else
          shapeData.shape_values[iQuad + iDoF * nQuadPointsPerDim][0] *
          ((d_isLDA and d_isGammPoint) ?
             std::sqrt(shapeData.quadrature.weight(iQuad)) :
             1);
#endif

    for (unsigned int iQuad2 = 0; iQuad2 < nQuadPointsPerDim; iQuad2++)
      for (unsigned int iQuad1 = 0; iQuad1 < nQuadPointsPerDim; iQuad1++)
        quadShapeFunctionGradientsAtQuadPoints[iQuad1 +
                                               iQuad2 * nQuadPointsPerDim] =
#if (DEAL_II_VERSION_MAJOR >= 9 && DEAL_II_VERSION_MINOR >= 6)
          shapeData
            .shape_gradients_collocation[iQuad1 + iQuad2 * nQuadPointsPerDim] *
          ((d_isLDA and d_isGammPoint) ?

             std::sqrt(shapeData.quadrature.weight(iQuad1)) /
               std::sqrt(shapeData.quadrature.weight(iQuad2)) :
             1);
#else
          shapeData.shape_gradients_collocation[iQuad1 +
                                                iQuad2 * nQuadPointsPerDim][0] *
          ((d_isLDA and d_isGammPoint) ?

             std::sqrt(shapeData.quadrature.weight(iQuad1)) /
               std::sqrt(shapeData.quadrature.weight(iQuad2)) :
             1);
#endif

    for (unsigned int iDoF = 0; iDoF < d_dofEDim; iDoF++)
      for (unsigned int iQuad = 0; iQuad < d_quadEDim; iQuad++)
        nodalShapeFunctionValuesAtQuadPointsEO[iQuad + iDoF * d_quadEDim] =
          (nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                iDoF * nQuadPointsPerDim] +
           nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                (nDofsPerDim - 1 - iDoF) *
                                                  nQuadPointsPerDim]) *
          0.5;

    for (unsigned int iDoF = 0; iDoF < d_dofODim; iDoF++)
      for (unsigned int iQuad = 0; iQuad < d_quadODim; iQuad++)
        nodalShapeFunctionValuesAtQuadPointsEO[iQuad + iDoF * d_quadODim +
                                               d_quadEDim * d_dofEDim] =
          (nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                iDoF * nQuadPointsPerDim] -
           nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                (nDofsPerDim - 1 - iDoF) *
                                                  nQuadPointsPerDim]) *
          0.5;

    for (unsigned int iQuad2 = 0; iQuad2 < d_quadEDim; iQuad2++)
      for (unsigned int iQuad1 = 0; iQuad1 < d_quadODim; iQuad1++)
        quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 + iQuad2 * d_quadODim] =
          (quadShapeFunctionGradientsAtQuadPoints[iQuad1 +
                                                  iQuad2 * nQuadPointsPerDim] +
           quadShapeFunctionGradientsAtQuadPoints
             [iQuad1 + (nQuadPointsPerDim - 1 - iQuad2) * nQuadPointsPerDim]) *
          0.5;

    for (unsigned int iQuad2 = 0; iQuad2 < d_quadODim; iQuad2++)
      for (unsigned int iQuad1 = 0; iQuad1 < d_quadEDim; iQuad1++)
        quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 + iQuad2 * d_quadEDim +
                                                 d_quadEDim * d_quadODim] =
          (quadShapeFunctionGradientsAtQuadPoints[iQuad1 +
                                                  iQuad2 * nQuadPointsPerDim] -
           quadShapeFunctionGradientsAtQuadPoints
             [iQuad1 + (nQuadPointsPerDim - 1 - iQuad2) * nQuadPointsPerDim]) *
          0.5;

    // Construct cellIndexToMacroCellSubCellIndexMap
    auto d_nMacroCells = d_matrixFreeDataPtr->n_cell_batches();
    auto cellPtr       = d_matrixFreeDataPtr
                     ->get_dof_handler(d_basisOperationsPtrHost->d_dofHandlerID)
                     .begin_active();
    auto endcPtr = d_matrixFreeDataPtr
                     ->get_dof_handler(d_basisOperationsPtrHost->d_dofHandlerID)
                     .end();

    std::map<dealii::CellId, size_type> cellIdToCellIndexMap;
    std::vector<unsigned int> cellIndexToMacroCellSubCellIndexMap(d_nCells);

    unsigned int iCell = 0;
    for (; cellPtr != endcPtr; cellPtr++)
      if (cellPtr->is_locally_owned())
        {
          cellIdToCellIndexMap[cellPtr->id()] = iCell;
          iCell++;
        }

    iCell = 0;
    for (unsigned int iMacroCell = 0; iMacroCell < d_nMacroCells; iMacroCell++)
      {
        const unsigned int numberSubCells =
          d_matrixFreeDataPtr->n_active_entries_per_cell_batch(iMacroCell);

        for (unsigned int iSubCell = 0; iSubCell < numberSubCells; iSubCell++)
          {
            cellPtr = d_matrixFreeDataPtr->get_cell_iterator(
              iMacroCell, iSubCell, d_basisOperationsPtrHost->d_dofHandlerID);

            size_type cellIndex = cellIdToCellIndexMap[cellPtr->id()];
            cellIndexToMacroCellSubCellIndexMap[cellIndex] = iCell;

            iCell++;
          }
      }

    // Initialize Jacobian matrix
    constexpr unsigned int dim = 3;
    dftfe::utils::MemoryStorage<T, dftfe::utils::MemorySpace::HOST>
      jacobianFactor(dim * dim * d_nCells);

    d_jacobianFactor.resize(jacobianFactor.size());

    auto cellOffsets = mappingData.data_index_offsets;

    for (auto iCellBatch = 0, cellCount = 0;
         iCellBatch < dofInfo.n_vectorization_lanes_filled[2].size();
         iCellBatch++)
      for (auto iCell = 0;
           iCell < dofInfo.n_vectorization_lanes_filled[2][iCellBatch];
           iCell++, cellCount++)
        for (auto d = 0; d < dim; d++)
          for (auto e = 0; e < dim; e++)
            for (auto f = 0; f < dim; f++)
              jacobianFactor[e + d * dim + cellCount * dim * dim] +=
                0.5 *
                mappingData.jacobians[0][cellOffsets[iCellBatch]][d][f][iCell] *
                mappingData.jacobians[0][cellOffsets[iCellBatch]][e][f][iCell] *
                mappingData.JxW_values[cellOffsets[iCellBatch]][iCell];

    for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
      for (unsigned int iDim = 0; iDim < dim * dim; iDim++)
        d_jacobianFactor[iDim + iCell * dim * dim] =
          jacobianFactor[iDim + cellIndexToMacroCellSubCellIndexMap[iCell] *
                                  dim * dim];

    // Create matrix-free maps
    std::shared_ptr<const dealii::Utilities::MPI::Partitioner>
      singleVectorPartitioner = d_matrixFreeDataPtr->get_vector_partitioner(
        d_basisOperationsPtrHost->d_dofHandlerID);

    distributedCPUVec<T> tempBatchedVector;

    vectorTools::createDealiiVector(singleVectorPartitioner,
                                    batchSize * (d_isComplex ? 2 : 1),
                                    tempBatchedVector);
    d_singleBatchPartitioner = tempBatchedVector.get_partitioner();

    tempGhostStorage.resize(d_singleBatchPartitioner->n_import_indices(), 0.0);
    tempCompressStorage.resize(d_singleBatchPartitioner->n_import_indices(),
                               0.0);

    dftfe::utils::MemoryStorage<unsigned int, dftfe::utils::MemorySpace::HOST>
      singleVectorGlobalToLocalMap(d_nDofsPerCell * d_nCells);
    d_singleVectorGlobalToLocalMap.resize(singleVectorGlobalToLocalMap.size());

    // Construct singleVectorGlobalToLocalMap with matrix-free cell ordering
    for (auto iCellBatch = 0, iCell = 0;
         iCellBatch < dofInfo.n_vectorization_lanes_filled[2].size();
         iCellBatch++)
      for (auto iCellLocal = 0;
           iCellLocal < dofInfo.n_vectorization_lanes_filled[2][iCellBatch];
           iCellLocal++, iCell++)
        {
          auto checkExpr =
            dofInfo.row_starts_plain_indices[iCellLocal +
                                             iCellBatch *
                                               dofInfo.vectorization_length] ==
            dealii::numbers::invalid_unsigned_int;

          auto trueClause =
            dofInfo.dof_indices.data() +
            dofInfo
              .row_starts[iCellLocal +
                          iCellBatch * dofInfo.vectorization_length]
              .first;

          auto falseClause =
            dofInfo.plain_dof_indices.data() +
            dofInfo.row_starts_plain_indices[iCellLocal +
                                             iCellBatch *
                                               dofInfo.vectorization_length];

          std::memcpy(singleVectorGlobalToLocalMap.data() +
                        iCell * d_nDofsPerCell,
                      checkExpr ? trueClause : falseClause,
                      d_nDofsPerCell * sizeof(unsigned int));
        }

    // Reorder cell numbering to cell-matrix order
    for (auto iCell = 0; iCell < d_nCells; iCell++)
      for (auto iDof = 0; iDof < d_nDofsPerCell; iDof++)
        d_singleVectorGlobalToLocalMap[iDof + iCell * d_nDofsPerCell] =
          singleVectorGlobalToLocalMap
            [iDof +
             cellIndexToMacroCellSubCellIndexMap[iCell] * d_nDofsPerCell];

    // Initialize constraints
    initConstraints();

    d_constrainingData.resize(nDofsPerDim * nDofsPerDim * nSubBatch);
    d_constrainedData.resize(4 * nDofsPerDim * nDofsPerDim * nSubBatch);
    d_temp.resize(nSubBatch);

    if (d_isPseudopotential)
      {
        // Construct TensorStructuredDoFMap
        auto &lexMap =
          d_matrixFreeDataPtr
            ->get_shape_info(d_basisOperationsPtrHost->d_dofHandlerID,
                             quadratureID)
            .lexicographic_numbering;

        // Construct CMatrixEntries and CMatrixEntriesConjugate in Lexicographic
        // Numbering
        d_ONCVnonLocalOperator->constructLexicoMappedCMatrix(
          d_CMatrixEntriesConjugate,
          d_CMatrixEntriesTranspose,
          lexMap,
          d_nCells);

        d_ONCVnonLocalOperator->initialiseFlattenedDataStructureMatrixFree(
          d_nVectors,
          subBatchSize,
          d_sphericalFnTimesWavefunMatrix,
          d_ONCVNonLocalProjectorTimesVectorBlock);

        d_atomCenteredSphericalFunctionContainer =
          d_ONCVnonLocalOperator->d_atomCenteredSphericalFunctionContainer;

        // Create JIT Pointers
        // const std::vector<unsigned int> &atomIdsInCurrentProcess =
        //   d_atomCenteredSphericalFunctionContainer
        //     ->getAtomIdsInCurrentProcess();
        // const std::vector<unsigned int> &atomicNumber =
        //   d_atomCenteredSphericalFunctionContainer->getAtomicNumbers();

        // JITPointers.resize(2);
        // JITGemmKernels.resize(2);

        // const unsigned int atomId = atomIdsInCurrentProcess[0];
        // unsigned int       Znum   = atomicNumber[atomId];

        // const unsigned int numberSphericalFunctions =
        //   d_atomCenteredSphericalFunctionContainer
        //     ->getTotalNumberOfSphericalFunctionsPerAtom(Znum);

        // mkl_jit_create_dgemm(&(JITPointers[0]),
        //                      MKL_COL_MAJOR,
        //                      MKL_NOTRANS,
        //                      MKL_NOTRANS,
        //                      batchSize,
        //                      numberSphericalFunctions,
        //                      d_nDofsPerCell,
        //                      1.0,
        //                      batchSize,
        //                      d_nDofsPerCell,
        //                      1.0,
        //                      batchSize);

        // mkl_jit_create_dgemm(&(JITPointers[1]),
        //                      MKL_COL_MAJOR,
        //                      MKL_NOTRANS,
        //                      MKL_NOTRANS,
        //                      batchSize,
        //                      d_nDofsPerCell,
        //                      numberSphericalFunctions,
        //                      1.0,
        //                      batchSize,
        //                      numberSphericalFunctions,
        //                      1.0,
        //                      batchSize);

        // for (auto i = 0; i < JITPointers.size(); i++)
        //   JITGemmKernels[i] = mkl_jit_get_dgemm_ptr(JITPointers[i]);
      }

#ifdef DFTFE_WITH_DEVICE
    if (d_useDevice)
      {
        d_MatrixFreeDevice = std::make_unique<
          dftfe::MatrixFreeDevice<T,
                                  nDofsPerDim,
                                  nQuadPointsPerDim,
                                  std::is_same_v<T, double> ? 4 : 8>>(
          d_nVectors, d_nCells, d_nOwnedDofs, d_nGhostDofs);

        std::shared_ptr<dealii::Utilities::MPI::Partitioner>
          batchedPartitionerForDevice;

        dftfe::vectorTools::createDealiiBatchedPartitioner(
          singleVectorPartitioner,
          d_nVectors,
          std::is_same_v<T, double> ? 4 : 8,
          batchedPartitionerForDevice);

        std::shared_ptr<dftfe::utils::mpi::MPIPatternP2P<memorySpace>>
          mpiPatternP2PDevice;

        dftfe::linearAlgebra::createMPIPatternFromDealiiPartitioner<
          DataType,
          memorySpace>(batchedPartitionerForDevice, mpiPatternP2PDevice);

        d_mpiCommunicatorP2P = std::make_unique<
          utils::mpi::MPICommunicatorP2P<DataType, memorySpace>>(
          mpiPatternP2PDevice, 1);

        // Device BCV Map
        dftfe::utils::MemoryStorage<unsigned int,
                                    dftfe::utils::MemorySpace::HOST>
          mapForDevice(d_nDofsPerCell * d_nCells * d_nBatch);

        auto &       taskGhostMap = singleVectorPartitioner->ghost_targets();
        unsigned int n_procs =
          dealii::Utilities::MPI::n_mpi_processes(mpi_communicator);
        std::vector<unsigned int> taskGhostStartIndices(n_procs, 0);

        for (unsigned int i = 0; i < taskGhostMap.size(); i++)
          taskGhostStartIndices[taskGhostMap[i].first] = taskGhostMap[i].second;

        unsigned int ghostSum = 0;

        for (unsigned int i = 0; i < taskGhostStartIndices.size(); i++)
          {
            unsigned int tmp = ghostSum;
            ghostSum += taskGhostStartIndices[i];
            taskGhostStartIndices[i] = tmp;
          }

        for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
          for (unsigned int iDof = 0; iDof < d_nDofsPerCell; iDof++)
            {
              unsigned int localToGlobal =
                d_singleVectorGlobalToLocalMap[iDof + d_nDofsPerCell * iCell];
              if (localToGlobal >= d_nOwnedDofs)
                {
                  unsigned int ownerId = 0;
                  while (taskGhostStartIndices[ownerId] <=
                         localToGlobal - d_nOwnedDofs)
                    {
                      ++ownerId;
                      if (ownerId == n_procs)
                        break;
                    }

                  --ownerId;
                  unsigned int ghostIdFromOwner =
                    localToGlobal - taskGhostStartIndices[ownerId] -
                    d_nOwnedDofs;
                  unsigned int nGhostsFromOwner =
                    ownerId == n_procs - 1 ?
                      singleVectorPartitioner->n_ghost_indices() -
                        taskGhostStartIndices[ownerId] :
                      taskGhostStartIndices[ownerId + 1] -
                        taskGhostStartIndices[ownerId];

                  for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
                    {
                      mapForDevice[iDof + d_nDofsPerCell * iCell +
                                   iBatch * d_nDofsPerCell * d_nCells] =
                        (d_nOwnedDofs + taskGhostStartIndices[ownerId]) *
                          d_nVectors +
                        ghostIdFromOwner * batchSize +
                        iBatch * nGhostsFromOwner * batchSize;
                    }
                }
              else
                {
                  for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
                    mapForDevice[iDof + d_nDofsPerCell * iCell +
                                 iBatch * d_nDofsPerCell * d_nCells] =
                      localToGlobal * batchSize +
                      iBatch * d_nOwnedDofs * batchSize;
                }
            }

        dftfe::utils::MemoryStorage<unsigned int,
                                    dftfe::utils::MemorySpace::HOST>
          ghostMapForDevice(d_nGhostDofs * d_nBatch);

        for (unsigned int iLocalDof = 0; iLocalDof < d_nRelaventDofs;
             ++iLocalDof)
          if (iLocalDof >= d_nOwnedDofs)
            {
              unsigned int ownerId = 0;
              while (taskGhostStartIndices[ownerId] <= iLocalDof - d_nOwnedDofs)
                {
                  ++ownerId;
                  if (ownerId == n_procs)
                    break;
                }
              --ownerId;
              unsigned int ghostIdFromOwner =
                iLocalDof - taskGhostStartIndices[ownerId] - d_nOwnedDofs;
              unsigned int nGhostsFromOwner =
                ownerId == n_procs - 1 ?
                  d_nGhostDofs - taskGhostStartIndices[ownerId] :
                  taskGhostStartIndices[ownerId + 1] -
                    taskGhostStartIndices[ownerId];

              for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
                ghostMapForDevice[iLocalDof - d_nOwnedDofs +
                                  iBatch * d_nGhostDofs] =
                  (d_nOwnedDofs + taskGhostStartIndices[ownerId]) * d_nBatch +
                  ghostIdFromOwner + iBatch * nGhostsFromOwner;
            }

        dftfe::utils::MemoryStorage<T, dftfe::utils::MemorySpace::HOST>
          shapeFunctionValueGradient(
            2 * d_quadEDim * d_dofEDim + 2 * d_quadODim * d_dofODim +
            4 * d_quadEDim * d_quadODim + nQuadPointsPerDim * nDofsPerDim +
            nQuadPointsPerDim);

        for (unsigned int iDoF = 0; iDoF < d_dofEDim; iDoF++)
          for (unsigned int iQuad = 0; iQuad < d_quadEDim; iQuad++)
            {
              shapeFunctionValueGradient[iQuad + iDoF * d_quadEDim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadEDim];

              shapeFunctionValueGradient[iDoF + iQuad * d_dofEDim +
                                         d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim +
                                         2 * d_quadEDim * d_quadODim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadEDim];
            }

        for (unsigned int iDoF = 0; iDoF < d_dofODim; iDoF++)
          for (unsigned int iQuad = 0; iQuad < d_quadODim; iQuad++)
            {
              shapeFunctionValueGradient[iQuad + iDoF * d_quadODim +
                                         d_quadEDim * d_dofEDim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadODim +
                                                       d_quadEDim * d_dofEDim];
              shapeFunctionValueGradient[iDoF + iQuad * d_dofODim +
                                         2 * d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim +
                                         2 * d_quadEDim * d_quadODim] =
                nodalShapeFunctionValuesAtQuadPointsEO[iQuad +
                                                       iDoF * d_quadODim +
                                                       d_quadEDim * d_dofEDim];
            }

        for (unsigned int iQuad1 = 0; iQuad1 < d_quadEDim; iQuad1++)
          for (unsigned int iQuad2 = 0; iQuad2 < d_quadODim; iQuad2++)
            {
              shapeFunctionValueGradient[iQuad2 + iQuad1 * d_quadODim +
                                         d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim] =
                quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 +
                                                         iQuad2 * d_quadODim];

              shapeFunctionValueGradient[iQuad1 + iQuad2 * d_quadEDim +
                                         2 * d_quadEDim * d_dofEDim +
                                         2 * d_quadODim * d_dofODim +
                                         2 * d_quadEDim * d_quadODim] =
                quadShapeFunctionGradientsAtQuadPointsEO[iQuad1 +
                                                         iQuad2 * d_quadODim];
            }

        for (unsigned int iQuad1 = 0; iQuad1 < d_quadODim; iQuad1++)
          for (unsigned int iQuad2 = 0; iQuad2 < d_quadEDim; iQuad2++)
            {
              shapeFunctionValueGradient[iQuad2 + iQuad1 * d_quadEDim +
                                         d_quadEDim * d_dofEDim +
                                         d_quadODim * d_dofODim +
                                         d_quadEDim * d_quadODim] =
                quadShapeFunctionGradientsAtQuadPointsEO
                  [iQuad1 + iQuad2 * d_quadEDim + d_quadEDim * d_quadODim];

              shapeFunctionValueGradient[iQuad1 + iQuad2 * d_quadODim +
                                         2 * d_quadEDim * d_dofEDim +
                                         2 * d_quadODim * d_dofODim +
                                         3 * d_quadEDim * d_quadODim] =
                quadShapeFunctionGradientsAtQuadPointsEO
                  [iQuad1 + iQuad2 * d_quadEDim + d_quadEDim * d_quadODim];
            }

        for (unsigned int iDoF = 0; iDoF < nDofsPerDim; iDoF++)
          for (unsigned int iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
            shapeFunctionValueGradient[iQuad + iDoF * nQuadPointsPerDim +
                                       2 * d_quadEDim * d_dofEDim +
                                       2 * d_quadODim * d_dofODim +
                                       4 * d_quadEDim * d_quadODim] =
              nodalShapeFunctionValuesAtQuadPoints[iQuad +
                                                   iDoF * nQuadPointsPerDim];

        for (unsigned int iQuad = 0; iQuad < nQuadPointsPerDim; iQuad++)
          shapeFunctionValueGradient[iQuad + 2 * d_quadEDim * d_dofEDim +
                                     2 * d_quadODim * d_dofODim +
                                     4 * d_quadEDim * d_quadODim +
                                     nQuadPointsPerDim * nDofsPerDim] =
            quadratureWeights[iQuad];

        d_MatrixFreeDevice->init(shapeFunctionValueGradient.data(),
                                 shapeFunctionValueGradient.size(),
                                 d_jacobianFactor,
                                 mapForDevice,
                                 ghostMapForDevice,
                                 d_cellInverseMassVector,
                                 d_cellInverseSqrtMassVector,
                                 d_constrainingNodeBuckets,
                                 d_constrainedNodeBuckets,
                                 d_weightMatrixList);
      }
#endif
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::destroyJITKernels()
  {
    // for (unsigned int i = 0; i < JITPointers.size(); i++)
    //   mkl_jit_destroy(JITPointers[i]);
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::initConstraints()
  {
    // Initialize cellInverseMassVector
    dftfe::utils::MemoryStorage<T, dftfe::utils::MemorySpace::HOST>
      cellInverseMassVector(d_nDofsPerCell * d_nCells),
      cellInverseSqrtMassVector(d_nDofsPerCell * d_nCells);

    for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
      for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
        {
          unsigned int cellDoFIdx = iDoF + iCell * d_nDofsPerCell;
          unsigned int dofIdx     = d_singleVectorGlobalToLocalMap[cellDoFIdx];

          unsigned int globalIdx =
            d_matrixFreeDataPtr
              ->get_vector_partitioner(d_basisOperationsPtrHost->d_dofHandlerID)
              ->local_to_global(dofIdx);

          if (d_constraintMatrixPtr->is_constrained(globalIdx))
            {
              cellInverseMassVector[cellDoFIdx]     = 1.0;
              cellInverseSqrtMassVector[cellDoFIdx] = 1.0;
            }
          else
            {
              cellInverseMassVector[cellDoFIdx] =
                d_basisOperationsPtrHost->inverseMassVectorBasisData()[dofIdx];
              cellInverseSqrtMassVector[cellDoFIdx] =
                d_basisOperationsPtrHost
                  ->inverseSqrtMassVectorBasisData()[dofIdx];
            }
        }

    d_cellInverseMassVector.resize(cellInverseMassVector.size());
    d_cellInverseMassVector.copyFrom(cellInverseMassVector);
    d_cellInverseSqrtMassVector.resize(cellInverseSqrtMassVector.size());
    d_cellInverseSqrtMassVector.copyFrom(cellInverseSqrtMassVector);

    // Initialize constraint data structures
    const dealii::IndexSet &locallyOwnedDofs =
      d_matrixFreeDataPtr
        ->get_vector_partitioner(d_basisOperationsPtrHost->d_dofHandlerID)
        ->locally_owned_range();

    setupConstraints(locallyOwnedDofs);

    const dealii::IndexSet &ghostDofs =
      d_matrixFreeDataPtr
        ->get_vector_partitioner(d_basisOperationsPtrHost->d_dofHandlerID)
        ->ghost_indices();

    setupConstraints(ghostDofs);
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::setupConstraints(const dealii::IndexSet &indexSet)
  {
    for (dealii::IndexSet::ElementIterator iter = indexSet.begin();
         iter != indexSet.end();
         iter++)
      if (d_constraintMatrixPtr->is_constrained(*iter))
        {
          bool isConstraintRhsExpandingOutOfIndexSet    = false;
          const dealii::types::global_dof_index lineDof = *iter;
          const std::vector<std::pair<dealii::types::global_dof_index, double>>
            *rowData = d_constraintMatrixPtr->get_constraint_entries(lineDof);

          for (unsigned int j = 0; j < rowData->size(); j++)
            {
              if (!(d_matrixFreeDataPtr
                      ->get_vector_partitioner(
                        d_basisOperationsPtrHost->d_dofHandlerID)
                      ->is_ghost_entry((*rowData)[j].first) ||
                    d_matrixFreeDataPtr
                      ->get_vector_partitioner(
                        d_basisOperationsPtrHost->d_dofHandlerID)
                      ->in_local_range((*rowData)[j].first)))
                {
                  isConstraintRhsExpandingOutOfIndexSet = true;
                  break;
                }
            }

          if (isConstraintRhsExpandingOutOfIndexSet)
            continue;

          std::vector<unsigned int> constrainingData(rowData->size());
          std::vector<T>            weightData(rowData->size());
          std::vector<T>            scaledInvMassWeightData(rowData->size());
          std::vector<T> scaledInvSqrtMassWeightData(rowData->size());

          for (auto i = 0; i < rowData->size(); i++)
            {
              constrainingData[i] =
                d_matrixFreeDataPtr
                  ->get_vector_partitioner(
                    d_basisOperationsPtrHost->d_dofHandlerID)
                  ->global_to_local((*rowData)[i].first);

              weightData[i] = (*rowData)[i].second;

              scaledInvMassWeightData[i] =
                ((*rowData)[i].second) *
                d_basisOperationsPtrHost
                  ->inverseMassVectorBasisData()[constrainingData[i]];

              scaledInvSqrtMassWeightData[i] =
                ((*rowData)[i].second) *
                d_basisOperationsPtrHost
                  ->inverseSqrtMassVectorBasisData()[constrainingData[i]];
            }

          bool         constraintExists = false;
          unsigned int constraintIndex  = 0;
          T inhomogenity = d_constraintMatrixPtr->get_inhomogeneity(lineDof);

          for (auto i = 0; i < d_constrainingNodeBuckets.size(); i++)
            if ((d_constrainingNodeBuckets[i] == constrainingData) &&
                (d_inhomogenityList[i] == inhomogenity))
              {
                constraintIndex  = i;
                constraintExists = true;
                break;
              }

          if (constraintExists)
            {
              d_constrainedNodeBuckets[constraintIndex].push_back(
                d_matrixFreeDataPtr
                  ->get_vector_partitioner(
                    d_basisOperationsPtrHost->d_dofHandlerID)
                  ->global_to_local(lineDof));

              d_weightMatrixList[constraintIndex].insert(
                d_weightMatrixList[constraintIndex].end(),
                weightData.begin(),
                weightData.end());

              d_scaledInvMassWeightMatrixList[constraintIndex].insert(
                d_scaledInvMassWeightMatrixList[constraintIndex].end(),
                scaledInvMassWeightData.begin(),
                scaledInvMassWeightData.end());

              d_scaledInvSqrtMassWeightMatrixList[constraintIndex].insert(
                d_scaledInvSqrtMassWeightMatrixList[constraintIndex].end(),
                scaledInvSqrtMassWeightData.begin(),
                scaledInvSqrtMassWeightData.end());
            }
          else
            {
              d_constrainedNodeBuckets.push_back(std::vector<unsigned int>(
                1,
                d_matrixFreeDataPtr
                  ->get_vector_partitioner(
                    d_basisOperationsPtrHost->d_dofHandlerID)
                  ->global_to_local(lineDof)));

              d_weightMatrixList.push_back(weightData);
              d_scaledInvMassWeightMatrixList.push_back(
                scaledInvMassWeightData);
              d_scaledInvSqrtMassWeightMatrixList.push_back(
                scaledInvSqrtMassWeightData);
              d_constrainingNodeBuckets.push_back(constrainingData);
              d_inhomogenityList.push_back(inhomogenity);
            }
        }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::
    setVJxW(dftfe::utils::MemoryStorage<double, memorySpace> &VeffJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &VeffExtPotJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &VGGAJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &KPointJxW,
            const double                                      kSquareTimesHalf,
            const unsigned int                                kPointIndex)
  {
    d_kPointIndex = kPointIndex;

    // VeffJxW and VeffExtPotJxW for matrix-free
    d_VeffJxW.resize(VeffJxW.size());

    for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
      for (unsigned int iQuad3 = 0; iQuad3 < nQuadPointsPerDim; iQuad3++)
        for (unsigned int iQuad2 = 0; iQuad2 < nQuadPointsPerDim; iQuad2++)
          for (unsigned int iQuad1 = 0; iQuad1 < nQuadPointsPerDim; iQuad1++)
            {
              auto cellJxWPtr =
                d_basisOperationsPtrHost->JxWBasisData().data() +
                iCell * d_nQuadsPerCell;

              T temp;

              unsigned int quadIdx =
                iQuad1 + iQuad2 * nQuadPointsPerDim +
                iQuad3 * nQuadPointsPerDim * nQuadPointsPerDim;

              if (!d_isComplex and d_isLDA)
                temp = quadratureWeights[iQuad1] * quadratureWeights[iQuad2] *
                       quadratureWeights[iQuad3];

              d_VeffJxW[quadIdx + iCell * d_nQuadsPerCell] =
                (VeffJxW[quadIdx + iCell * d_nQuadsPerCell] +
                 VeffExtPotJxW[quadIdx + iCell * d_nQuadsPerCell] +
                 kSquareTimesHalf * cellJxWPtr[quadIdx]) /
                ((!d_isComplex and d_isLDA) ? temp : 1);
            }

    if (!d_isLDA)
      {
        d_VGGAJxW.resize(VGGAJxW.size());
        for (unsigned int i = 0; i < VGGAJxW.size(); i++)
          d_VGGAJxW[i] = VGGAJxW[i];
      }

    if constexpr (d_isComplex)
      {
        d_KPointJxW.resize(KPointJxW.size());
        for (unsigned int i = 0; i < KPointJxW.size(); i++)
          d_KPointJxW[i] = KPointJxW[i];
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::reshapeGlobalToBlock(dataTypes::number
                                                   *__restrict__ eigenVector,
                                                 unsigned int
                                                      totalNumberWaveFunctions,
                                                 bool isXBlock,
                                                 bool CVtoBCV)
  {
    constexpr unsigned int nSubBatch = batchSize / subBatchSize;
    unsigned int nTotalWaveFnBatch   = totalNumberWaveFunctions / subBatchSize;

    dealii::AlignedVector<dftfe::VectorizedArray<T, subBatchSize>>
      &eigenVectorBlock = isXBlock ? XBlock : YBlock;

    if constexpr (d_isComplex)
      {
        for (unsigned int iNode = 0; iNode < d_nOwnedDofs; iNode++)
          for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
            for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
              for (unsigned int iSIMD = 0; iSIMD < subBatchSize; iSIMD++)
                for (unsigned int iComplex = 0; iComplex < 2; iComplex++)
                  {
                    unsigned int idxL =
                      iComplex + (iSubBatch + iNode * nSubBatch +
                                  iBatch * nSubBatch * d_nOwnedDofs) *
                                   2;

                    unsigned int idxR =
                      iComplex + (iSIMD + (iSubBatch + iBatch * nSubBatch +
                                           iNode * nTotalWaveFnBatch) *
                                            subBatchSize) *
                                   2;

                    if (CVtoBCV)
                      eigenVectorBlock[idxL][iSIMD] =
                        *((double *)eigenVector + idxR);
                    else
                      *((double *)eigenVector + idxR) =
                        eigenVectorBlock[idxL][iSIMD];
                  }
      }
    else
      {
        for (unsigned int iNode = 0; iNode < d_nOwnedDofs; iNode++)
          for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
            for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
              for (unsigned int iSIMD = 0; iSIMD < subBatchSize; iSIMD++)
                {
                  unsigned int idxL = iSubBatch + iNode * nSubBatch +
                                      iBatch * nSubBatch * d_nOwnedDofs;

                  unsigned int idxR = iSIMD + (iSubBatch + iBatch * nSubBatch +
                                               iNode * nTotalWaveFnBatch) *
                                                subBatchSize;

                  if (CVtoBCV)
                    eigenVectorBlock[idxL][iSIMD] =
                      *((double *)eigenVector + idxR);
                  else
                    *((double *)eigenVector + idxR) =
                      eigenVectorBlock[idxL][iSIMD];
                }
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::reshapeBlockToBlock(DataType *__restrict__ src,
                                                bool isXBlock,
                                                bool CVtoBCV)
  {
    constexpr unsigned int nSubBatch = batchSize / subBatchSize;

    dealii::AlignedVector<dftfe::VectorizedArray<T, subBatchSize>> &dst =
      isXBlock ? XBlock : YBlock;

    T *__restrict__ dstPtr = (T *)dst.data();
    T *__restrict__ srcPtr = (T *)src;

    for (unsigned int iNode = 0; iNode < d_nOwnedDofs; iNode++)
      for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
        for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
          for (unsigned int iSIMD = 0; iSIMD < subBatchSize; iSIMD++)
            for (unsigned int iComplex = 0; iComplex < (d_isComplex ? 2 : 1);
                 iComplex++)
              {
                unsigned int idxL =
                  iSIMD + (iComplex + (iSubBatch + iNode * nSubBatch +
                                       iBatch * nSubBatch * d_nOwnedDofs) *
                                        (d_isComplex ? 2 : 1)) *
                            subBatchSize;

                unsigned int idxR =
                  iComplex + (iSIMD + (iSubBatch + iBatch * nSubBatch +
                                       iNode * nSubBatch * d_nBatch) *
                                        subBatchSize) *
                               (d_isComplex ? 2 : 1);

                if (CVtoBCV)
                  dstPtr[idxL] = srcPtr[idxR];
                else
                  srcPtr[idxR] = dstPtr[idxL];
              }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::reshapeBlockToTempBlock(dataTypes::number
                                                      *__restrict__ src,
                                                    bool CVtoBCV)
  {
    constexpr unsigned int nSubBatch = batchSize / subBatchSize;

    T *__restrict__ dstPtr      = (T *)tempBlock.data();
    double *__restrict__ srcPtr = (double *)src;

    for (unsigned int iNode = 0; iNode < d_nOwnedDofs; iNode++)
      for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
        for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
          for (unsigned int iSIMD = 0; iSIMD < subBatchSize; iSIMD++)
            for (unsigned int iComplex = 0; iComplex < (d_isComplex ? 2 : 1);
                 iComplex++)
              {
                unsigned int idxL =
                  iSIMD + (iComplex + (iSubBatch + iNode * nSubBatch +
                                       iBatch * nSubBatch * d_nOwnedDofs) *
                                        (d_isComplex ? 2 : 1)) *
                            subBatchSize;

                unsigned int idxR =
                  iComplex + (iSIMD + (iSubBatch + iBatch * nSubBatch +
                                       iNode * nSubBatch * d_nBatch) *
                                        subBatchSize) *
                               (d_isComplex ? 2 : 1);

                if (CVtoBCV)
                  dstPtr[idxL] = (T)srcPtr[idxR];
                else
                  dstPtr[idxR] = (T)srcPtr[idxL];
              }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::ApaBD(double *__restrict__ eigenValuesFiltered,
                                  T alpha)
  {
    constexpr unsigned int nSubBatch = (batchSize / subBatchSize);
    dftfe::VectorizedArray<T, subBatchSize> temp;

    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
      for (unsigned int iNode = 0; iNode < d_nOwnedDofs; iNode++)
        for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
          {
            for (unsigned int iSIMD = 0; iSIMD < subBatchSize; iSIMD++)
              temp[iSIMD] =
                eigenValuesFiltered[iSIMD + (iSubBatch + iBatch * nSubBatch) *
                                              subBatchSize];

            for (unsigned int iComplex = 0; iComplex < (d_isComplex ? 2 : 1);
                 iComplex++)
              {
                unsigned int idx =
                  iComplex + (iSubBatch + iNode * nSubBatch +
                              iBatch * nSubBatch * d_nOwnedDofs) *
                               (d_isComplex ? 2 : 1);

                YBlock[idx] = YBlock[idx] + alpha * tempBlock[idx] * temp;
              }
          }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::computeResidual(std::vector<T> &residualNormSquare,
                                            const std::vector<T> &eigenValues,
                                            unsigned int          jvec)
  {
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);

    dftfe::VectorizedArray<T, subBatchSize> res;

    if constexpr (d_isComplex)
      {
        dftfe::VectorizedArray<T, subBatchSize> eigen, temp;

        for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
          {
            unsigned int idxE = iBatch * subBatchSize + jvec;

            eigen.load(eigenValues.data() + idxE);
            temp = 0;

            for (unsigned int idx = 0; idx < nSubBatch * d_nOwnedDofs; idx++)
              {
                unsigned int idxV = idx + iBatch * nSubBatch * d_nOwnedDofs;

                res = YBlock[idxV] - eigen * XBlock[idxV];

                temp += res * res;
              }

            temp.store(residualNormSquare.data() + idxE);
          }
      }
    else
      {
        dealii::AlignedVector<dftfe::VectorizedArray<T, subBatchSize>> temp(
          nSubBatch),
          eigen(nSubBatch);

        for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
          {
            unsigned int idxE =
              (iBatch * nSubBatch + jvec / subBatchSize) * subBatchSize;

            for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
              {
                temp[iSubBatch] = 0;
                eigen[iSubBatch].load(eigenValues.data() + idxE +
                                      iSubBatch * subBatchSize);
              }

            for (unsigned int iNode = 0; iNode < d_nOwnedDofs; iNode++)
              for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                   iSubBatch++)
                {
                  unsigned int idxV = iSubBatch + iNode * nSubBatch +
                                      iBatch * nSubBatch * d_nOwnedDofs;

                  res = YBlock[idxV] - eigen[iSubBatch] * XBlock[idxV];

                  temp[iSubBatch] += res * res;
                }

            for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
              temp[iSubBatch].store(residualNormSquare.data() + idxE +
                                    iSubBatch * subBatchSize);
          }
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::swap()
  {
    std::swap(XBlock, YBlock);
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::print()
  {
    double sum  = 0.0;
    double norm = 0.0;

    T *YBlockPtr = (T *)(YBlock.data());
    T *XBlockPtr = (T *)(XBlock.data());

    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);

    const unsigned int size = (nSubBatch * d_nOwnedDofs * d_nBatch +
                               nSubBatch * d_nGhostDofs * d_nBatch) *
                              subBatchSize;

    if constexpr (std::is_same_v<T, double>)
      {
        d_BLASWrapperPtr->xnrm2(size, YBlockPtr, 1, mpi_communicator, &norm);
        pcout << "dst: " << norm << std::endl;

        norm = 0.0;
        d_BLASWrapperPtr->xnrm2(size, XBlockPtr, 1, mpi_communicator, &norm);
        pcout << "src: " << norm << std::endl;
      }
    else
      {
        for (int i = 0; i < size; i++)
          {
            double temp = YBlockPtr[i] * YBlockPtr[i];
            sum += temp;
          }

        d_BLASWrapperPtr->xnrm2(1, &sum, 1, mpi_communicator, &norm);
        pcout << "dst: " << norm << std::endl;

        sum  = 0.0;
        norm = 0.0;

        for (int i = 0; i < size; i++)
          {
            double temp = XBlockPtr[i] * XBlockPtr[i];
            sum += temp;
          }

        d_BLASWrapperPtr->xnrm2(1, &sum, 1, mpi_communicator, &norm);
        pcout << "src: " << norm << std::endl;
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::setZero()
  {
    std::memset((T *)(YBlock.data()),
                0,
                YBlock.size() * subBatchSize * sizeof(T));
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::
    applyCconjtransOnX(
      const dftfe::VectorizedArray<T, subBatchSize> *__restrict__ X,
      const unsigned int cellIdx)
  {
    const std::vector<unsigned int> &atomicNumber =
      d_atomCenteredSphericalFunctionContainer->getAtomicNumbers();
    const std::map<unsigned int, std::vector<int>> &sparsityPattern =
      d_atomCenteredSphericalFunctionContainer->getSparsityPattern();
    const std::vector<int> &atomIdsInElement =
      d_atomCenteredSphericalFunctionContainer->getAtomIdsInElement(cellIdx);

    if constexpr (d_isComplex)
      {
        for (const unsigned int &atomId : atomIdsInElement)
          {
            unsigned int       Znum = atomicNumber[atomId];
            const unsigned int numberSphericalFunctions =
              d_atomCenteredSphericalFunctionContainer
                ->getTotalNumberOfSphericalFunctionsPerAtom(Znum);
            const unsigned int nonZeroElementMatrixId =
              sparsityPattern.find(atomId)->second[cellIdx];

            const std::complex<T> *__restrict__ Cconj =
              &d_CMatrixEntriesConjugate[atomId][nonZeroElementMatrixId]
                                        [d_kPointIndex * d_nDofsPerCell *
                                         numberSphericalFunctions];

            constexpr unsigned int nSubBatch = (d_isComplex ? 2 : 1);

            dftfe::VectorizedArray<T, subBatchSize> tempReal, tempImag;
            dftfe::VectorizedArray<T, subBatchSize>
              *__restrict__ sphericalFnTimesWaveFn =
                d_sphericalFnTimesWavefunMatrix[atomId].data();

            for (unsigned int iSF = 0; iSF < numberSphericalFunctions; iSF++)
              {
                tempReal =
                  X[0] * Cconj[iSF * d_nDofsPerCell].real() -
                  (d_isGammPoint ? 0 :
                                   X[1] * Cconj[iSF * d_nDofsPerCell].imag());

                tempImag =
                  (d_isGammPoint ? 0 :
                                   X[0] * Cconj[iSF * d_nDofsPerCell].imag()) +
                  X[1] * Cconj[iSF * d_nDofsPerCell].real();

                for (unsigned int iDoF = 1; iDoF < d_nDofsPerCell; iDoF++)
                  {
                    tempReal += X[iDoF * nSubBatch] *
                                  Cconj[iDoF + iSF * d_nDofsPerCell].real() -
                                (d_isGammPoint ?
                                   0 :
                                   X[1 + iDoF * nSubBatch] *
                                     Cconj[iDoF + iSF * d_nDofsPerCell].imag());

                    tempImag +=
                      (d_isGammPoint ?
                         0 :
                         X[iDoF * nSubBatch] *
                           Cconj[iDoF + iSF * d_nDofsPerCell].imag()) +
                      X[1 + iDoF * nSubBatch] *
                        Cconj[iDoF + iSF * d_nDofsPerCell].real();
                  }

                sphericalFnTimesWaveFn[iSF * nSubBatch] += tempReal;
                sphericalFnTimesWaveFn[1 + iSF * nSubBatch] += tempImag;
              }
          }
      }
    else
      {
        for (const unsigned int &atomId : atomIdsInElement)
          {
            unsigned int       Znum = atomicNumber[atomId];
            const unsigned int numberSphericalFunctions =
              d_atomCenteredSphericalFunctionContainer
                ->getTotalNumberOfSphericalFunctionsPerAtom(Znum);
            const unsigned int nonZeroElementMatrixId =
              sparsityPattern.find(atomId)->second[cellIdx];

            const T *Cconj =
              &d_CMatrixEntriesConjugate[atomId][nonZeroElementMatrixId]
                                        [d_nDofsPerCell *
                                         numberSphericalFunctions *
                                         d_kPointIndex];

            constexpr T one(1.0);

            T *__restrict__ sphericalFnTimesWaveFn =
              (T *)(d_sphericalFnTimesWavefunMatrix[atomId].data());
            // T *XJIT = (T *)X;

            // JITGemmKernels[0](JITPointers[0],
            //                   XJIT,
            //                   Cconj,
            //                   sphericalFnTimesWaveFn);

            d_BLASWrapperPtr->xgemm('N',
                                    'N',
                                    batchSize,
                                    numberSphericalFunctions,
                                    d_nDofsPerCell,
                                    &one,
                                    (T *)X,
                                    batchSize,
                                    Cconj,
                                    d_nDofsPerCell,
                                    &one,
                                    sphericalFnTimesWaveFn,
                                    batchSize);
          }
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::applyAllReduceOnCconjtransX(const unsigned int
                                                                   batchIdx,
                                                        const bool skipComm)
  {
    const std::vector<unsigned int> &atomIdsInProc =
      d_atomCenteredSphericalFunctionContainer->getAtomIdsInCurrentProcess();
    const std::vector<unsigned int> &atomicNumber =
      d_atomCenteredSphericalFunctionContainer->getAtomicNumbers();
    T *__restrict__ ONCVNonLocalBlockPtr =
      (T *)d_ONCVNonLocalProjectorTimesVectorBlock.data();

    if constexpr (d_isComplex)
      {
        for (const unsigned int &atomId : atomIdsInProc)
          {
            unsigned int       Znum = atomicNumber[atomId];
            const unsigned int numberSphericalFunctions =
              d_atomCenteredSphericalFunctionContainer
                ->getTotalNumberOfSphericalFunctionsPerAtom(Znum);
            const T *__restrict__ sphericalFnTimesWaveFn =
              (T *)(d_sphericalFnTimesWavefunMatrix[atomId].data());

            for (unsigned int iSF = 0; iSF < numberSphericalFunctions; iSF++)
              {
                const unsigned int globalID =
                  d_ONCVnonLocalOperator
                    ->d_sphericalFunctionIdsNumberingMapCurrentProcess
                    .find(std::make_pair(atomId, iSF))
                    ->second;

                const unsigned int globalToLocalId =
                  d_ONCVNonLocalProjectorTimesVectorBlock.getMPIPatternP2P()
                    ->globalToLocal(globalID);

                // batchSize / subBatchSize = 1 for complex, 2 for real
                // Here, nSubBatch = 1
                for (unsigned int iSIMD = 0; iSIMD < subBatchSize; iSIMD++)
                  for (unsigned int iComplex = 0; iComplex < 2; iComplex++)
                    {
                      ONCVNonLocalBlockPtr[iComplex + iSIMD * 2 +
                                           batchIdx * 2 * subBatchSize +
                                           globalToLocalId * 2 * subBatchSize *
                                             d_nBatch] =
                        sphericalFnTimesWaveFn[iSIMD + iComplex * subBatchSize +
                                               iSF * 2 * subBatchSize];
                    }
              }
          }
      }
    else
      {
        for (const unsigned int &atomId : atomIdsInProc)
          {
            unsigned int       Znum = atomicNumber[atomId];
            const unsigned int numberSphericalFunctions =
              d_atomCenteredSphericalFunctionContainer
                ->getTotalNumberOfSphericalFunctionsPerAtom(Znum);

            for (unsigned int iSF = 0; iSF < numberSphericalFunctions; iSF++)
              {
                const unsigned int globalID =
                  d_ONCVnonLocalOperator
                    ->d_sphericalFunctionIdsNumberingMapCurrentProcess
                    .find(std::make_pair(atomId, iSF))
                    ->second;

                std::memcpy(d_ONCVNonLocalProjectorTimesVectorBlock.data() +
                              batchIdx * batchSize +
                              d_ONCVNonLocalProjectorTimesVectorBlock
                                  .getMPIPatternP2P()
                                  ->globalToLocal(globalID) *
                                batchSize * d_nBatch,
                            d_sphericalFnTimesWavefunMatrix[atomId].begin() +
                              iSF * (batchSize / subBatchSize),
                            batchSize * sizeof(T));
              }
          }
      }

    if (!skipComm)
      {
        d_ONCVNonLocalProjectorTimesVectorBlock.accumulateAddLocallyOwned(1);
        d_ONCVNonLocalProjectorTimesVectorBlock.updateGhostValues(1);
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::applyVOnCconjtransX(const bool
                                                  flagCopyResultsToMatrix)
  {
    const std::vector<unsigned int> &atomicNumber =
      d_atomCenteredSphericalFunctionContainer->getAtomicNumbers();
    const std::vector<unsigned int> &atomIdsInProc =
      d_atomCenteredSphericalFunctionContainer->getAtomIdsInCurrentProcess();

    unsigned int iAtom = 0;

    for (const unsigned int &atomId : atomIdsInProc)
      {
        const unsigned int Znum = atomicNumber[atomId];
        const unsigned int numberSphericalFunctions =
          d_atomCenteredSphericalFunctionContainer
            ->getTotalNumberOfSphericalFunctionsPerAtom(Znum);

        DataType *__restrict__ sphericalFnTimesWaveFn =
          (DataType *)(d_sphericalFnTimesWavefunMatrix[atomId].data());

        for (unsigned int iSF = 0; iSF < numberSphericalFunctions; iSF++)
          {
            DataType nonlocalConstantV;

#ifdef USE_COMPLEX
            reinterpret_cast<T(&)[2]>(nonlocalConstantV)[0] =
              d_oncvClassPtr
                ->getCouplingMatrix()[iSF + iAtom * numberSphericalFunctions]
                .real();

            reinterpret_cast<T(&)[2]>(nonlocalConstantV)[1] =
              d_oncvClassPtr
                ->getCouplingMatrix()[iSF + iAtom * numberSphericalFunctions]
                .imag();
#else
            nonlocalConstantV =
              d_oncvClassPtr
                ->getCouplingMatrix()[iSF + iAtom * numberSphericalFunctions];
#endif

            const unsigned int localId =
              d_ONCVNonLocalProjectorTimesVectorBlock.getMPIPatternP2P()
                ->globalToLocal(
                  d_ONCVnonLocalOperator
                    ->d_sphericalFunctionIdsNumberingMapCurrentProcess
                    .find(std::make_pair(atomId, iSF))
                    ->second);

            if (flagCopyResultsToMatrix)
              std::transform(d_ONCVNonLocalProjectorTimesVectorBlock.begin() +
                               localId * d_nVectors,
                             d_ONCVNonLocalProjectorTimesVectorBlock.begin() +
                               localId * d_nVectors + d_nVectors,
                             sphericalFnTimesWaveFn + iSF * d_nVectors,
                             [&nonlocalConstantV](auto &temp) {
                               return nonlocalConstantV * temp;
                             });
            else
              d_BLASWrapperPtr->xscal(
                d_ONCVNonLocalProjectorTimesVectorBlock.begin() +
                  localId * d_nVectors,
                nonlocalConstantV,
                d_nVectors);
          }
        iAtom++;
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline void
  MatrixFree<
    T,
    memorySpace,
    nDofsPerDim,
    nQuadPointsPerDim,
    batchSize,
    subBatchSize>::applyCOnVCconjtransX(dftfe::VectorizedArray<T, subBatchSize>
                                          *__restrict__ Xout,
                                        const unsigned int cellIdx)
  {
    constexpr DataType one(1.0);

    const std::vector<unsigned int> &atomicNumber =
      d_atomCenteredSphericalFunctionContainer->getAtomicNumbers();
    const std::map<unsigned int, std::vector<int>> &sparsityPattern =
      d_atomCenteredSphericalFunctionContainer->getSparsityPattern();
    const std::vector<int> &atomIdsInElement =
      d_atomCenteredSphericalFunctionContainer->getAtomIdsInElement(cellIdx);

    for (const unsigned int &atomId : atomIdsInElement)
      {
        unsigned int       Znum = atomicNumber[atomId];
        const unsigned int numberSphericalFunctions =
          d_atomCenteredSphericalFunctionContainer
            ->getTotalNumberOfSphericalFunctionsPerAtom(Znum);
        const unsigned int nonZeroElementMatrixId =
          sparsityPattern.find(atomId)->second[cellIdx];

        const DataType *__restrict__ Ctrans =
          &d_CMatrixEntriesTranspose[atomId][nonZeroElementMatrixId]
                                    [d_kPointIndex * numberSphericalFunctions *
                                     d_nDofsPerCell];

        const DataType *__restrict__ sphericalFnTimesWaveFn =
          (DataType *)(d_sphericalFnTimesWavefunMatrix[atomId].data());

        // T *XJIT = (T *)Xout;

        // JITGemmKernels[1](JITPointers[1],
        //                   sphericalFnTimesWaveFn,
        //                   Ctrans,
        //                   XJIT);

        d_BLASWrapperPtr->xgemm('N',
                                'N',
                                d_nVectors,
                                d_nDofsPerCell,
                                numberSphericalFunctions,
                                &one,
                                sphericalFnTimesWaveFn,
                                d_nVectors,
                                Ctrans,
                                numberSphericalFunctions,
                                &one,
                                (DataType *)Xout,
                                d_nVectors);
      }
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::evalHXStiffness(const unsigned int iCell)
  {
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);

    unsigned int threadShift =
      omp_get_thread_num() * nSubBatch * d_nQuadsPerCell *
      ((d_isComplex or !d_isLDA or !d_isGammPoint) ? 5 : 4);

    if (d_hasNonlocalComponents and
        d_ONCVnonLocalOperator->atomSupportInElement(iCell))
      {
#pragma omp critical(AXCheby_Cconj)
        applyCconjtransOnX(arrayX + threadShift, iCell);
      }

    matMulShapeEO<T,
                  nSubBatch * nDofsPerDim * nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  1,
                  false,
                  true>(arrayX + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulShapeEO<T,
                  nSubBatch * nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  false,
                  true>(arrayW + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayX + threadShift);

    matMulShapeEO<T,
                  nSubBatch,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim * nQuadPointsPerDim,
                  false,
                  true>(arrayX + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 1,
                 false,
                 true>(arrayW + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayZ + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 false,
                 true>(arrayW + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayY + threadShift);

    matMulGradEO<T,
                 nSubBatch,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim * nQuadPointsPerDim,
                 false,
                 true>(arrayW + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayX + threadShift);

    // batchSize / subBatchSize = 1 for complex, 2 for real
    // nSubBatch = 2 for both
    if (d_isComplex and !d_isGammPoint)
      {
        for (unsigned int iQuad = 0; iQuad < d_nQuadsPerCell; iQuad++)
          {
            unsigned int idx = iQuad * 3 + iCell * 3 * d_nQuadsPerCell;

            arrayV[1 + iQuad * nSubBatch + threadShift] =
              d_KPointJxW[idx] * arrayX[iQuad * nSubBatch + threadShift] +
              d_KPointJxW[1 + idx] * arrayY[iQuad * nSubBatch + threadShift] +
              d_KPointJxW[2 + idx] * arrayZ[iQuad * nSubBatch + threadShift];

            arrayV[iQuad * nSubBatch + threadShift] =
              -(d_KPointJxW[idx] * arrayX[1 + iQuad * nSubBatch + threadShift] +
                d_KPointJxW[1 + idx] *
                  arrayY[1 + iQuad * nSubBatch + threadShift] +
                d_KPointJxW[2 + idx] *
                  arrayZ[1 + iQuad * nSubBatch + threadShift]);
          }

        for (unsigned int iQuad3 = 0; iQuad3 < nQuadPointsPerDim; iQuad3++)
          for (unsigned int iQuad2 = 0; iQuad2 < nQuadPointsPerDim; iQuad2++)
            for (unsigned int iQuad1 = 0; iQuad1 < nQuadPointsPerDim; iQuad1++)
              {
                T temp = quadratureWeights[iQuad1] * quadratureWeights[iQuad2] *
                         quadratureWeights[iQuad3];

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  {
                    unsigned int idx =
                      iSubBatch +
                      (iQuad1 + iQuad2 * nQuadPointsPerDim +
                       iQuad3 * nQuadPointsPerDim * nQuadPointsPerDim) *
                        nSubBatch +
                      threadShift;

                    arrayX[idx] = temp * arrayX[idx];
                    arrayY[idx] = temp * arrayY[idx];
                    arrayZ[idx] = temp * arrayZ[idx];
                  }
              }
      }

    matMul<T,
           nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim *
             nQuadPointsPerDim,
           3,
           3,
           1,
           false,
           true>(arrayX + threadShift,
                 d_jacobianFactor.data() + iCell * 9,
                 arrayX + threadShift);

    matMulGradEO<T,
                 nSubBatch,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim * nQuadPointsPerDim,
                 false,
                 false>(arrayX + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 true,
                 false>(arrayY + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 1,
                 true,
                 false>(arrayZ + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    if (d_isComplex and !d_isGammPoint)
      for (unsigned int idx = threadShift; idx < nSubBatch * d_nQuadsPerCell;
           idx++)
        arrayW[idx] += arrayV[idx];

    matMulShapeEO<T,
                  nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  1,
                  false,
                  false>(arrayW + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayX + threadShift);

    matMulShapeEO<T,
                  nSubBatch * nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  false,
                  false>(arrayX + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayW + threadShift);

    matMulShapeEO<T,
                  nSubBatch,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim * nDofsPerDim,
                  false,
                  false>(arrayW + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayX + threadShift);
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::evalHXLDA(const unsigned int iCell)
  {
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);

    unsigned int threadShift =
      omp_get_thread_num() * nSubBatch * d_nQuadsPerCell *
      ((d_isComplex or !d_isLDA or !d_isGammPoint) ? 5 : 4);

    if (d_hasNonlocalComponents and
        d_ONCVnonLocalOperator->atomSupportInElement(iCell))
      {
#pragma omp critical(AXCheby_Cconj)
        applyCconjtransOnX(arrayX + threadShift, iCell);
      }

    matMulShapeEO<T,
                  nSubBatch * nDofsPerDim * nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  1,
                  false,
                  true>(arrayX + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulShapeEO<T,
                  nSubBatch * nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  false,
                  true>(arrayW + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayX + threadShift);

    matMulShapeEO<T,
                  nSubBatch,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim * nQuadPointsPerDim,
                  false,
                  true>(arrayX + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 1,
                 false,
                 true>(arrayW + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayZ + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 false,
                 true>(arrayW + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayY + threadShift);

    matMulGradEO<T,
                 nSubBatch,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim * nQuadPointsPerDim,
                 false,
                 true>(arrayW + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayX + threadShift);

    // batchSize / subBatchSize = 1 for complex, 2 for real
    // nSubBatch = 2 for both
    if constexpr (d_isComplex)
      {
        for (unsigned int iQuad = 0; iQuad < d_nQuadsPerCell; iQuad++)
          {
            unsigned int idx = iQuad * 3 + iCell * 3 * d_nQuadsPerCell;

            arrayV[1 + iQuad * nSubBatch + threadShift] =
              d_KPointJxW[idx] * arrayX[iQuad * nSubBatch + threadShift] +
              d_KPointJxW[1 + idx] * arrayY[iQuad * nSubBatch + threadShift] +
              d_KPointJxW[2 + idx] * arrayZ[iQuad * nSubBatch + threadShift];

            arrayV[iQuad * nSubBatch + threadShift] =
              -(d_KPointJxW[idx] * arrayX[1 + iQuad * nSubBatch + threadShift] +
                d_KPointJxW[1 + idx] *
                  arrayY[1 + iQuad * nSubBatch + threadShift] +
                d_KPointJxW[2 + idx] *
                  arrayZ[1 + iQuad * nSubBatch + threadShift]);
          }

        for (unsigned int iQuad3 = 0; iQuad3 < nQuadPointsPerDim; iQuad3++)
          for (unsigned int iQuad2 = 0; iQuad2 < nQuadPointsPerDim; iQuad2++)
            for (unsigned int iQuad1 = 0; iQuad1 < nQuadPointsPerDim; iQuad1++)
              {
                T temp = quadratureWeights[iQuad1] * quadratureWeights[iQuad2] *
                         quadratureWeights[iQuad3];

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  {
                    unsigned int idx =
                      iSubBatch +
                      (iQuad1 + iQuad2 * nQuadPointsPerDim +
                       iQuad3 * nQuadPointsPerDim * nQuadPointsPerDim) *
                        nSubBatch +
                      threadShift;

                    arrayX[idx] = temp * arrayX[idx];
                    arrayY[idx] = temp * arrayY[idx];
                    arrayZ[idx] = temp * arrayZ[idx];
                  }
              }
      }

    matMul<T,
           nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim *
             nQuadPointsPerDim,
           3,
           3,
           1,
           false,
           true>(arrayX + threadShift,
                 d_jacobianFactor.data() + iCell * 9,
                 arrayX + threadShift);

    matMulGradEO<T,
                 nSubBatch,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim * nQuadPointsPerDim,
                 false>(arrayX + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift,
                        d_VeffJxW.data() + iCell * d_nQuadsPerCell);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 true,
                 false>(arrayY + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 1,
                 true,
                 false>(arrayZ + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    if constexpr (d_isComplex)
      for (unsigned int idx = threadShift; idx < nSubBatch * d_nQuadsPerCell;
           idx++)
        arrayW[idx] += arrayV[idx];

    matMulShapeEO<T,
                  nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  1,
                  false,
                  false>(arrayW + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayX + threadShift);

    matMulShapeEO<T,
                  nSubBatch * nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  false,
                  false>(arrayX + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayW + threadShift);

    matMulShapeEO<T,
                  nSubBatch,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim * nDofsPerDim,
                  false,
                  false>(arrayW + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayX + threadShift);
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::evalHXGGA(const unsigned int iCell)
  {
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);

    unsigned int threadShift =
      omp_get_thread_num() * nSubBatch * d_nQuadsPerCell *
      ((d_isComplex or !d_isLDA or !d_isGammPoint) ? 5 : 4);

    if (d_hasNonlocalComponents and
        d_ONCVnonLocalOperator->atomSupportInElement(iCell))
      {
#pragma omp critical(AXCheby_Cconj)
        applyCconjtransOnX(arrayX + threadShift, iCell);
      }

    matMulShapeEO<T,
                  nSubBatch * nDofsPerDim * nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  1,
                  false,
                  true>(arrayX + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulShapeEO<T,
                  nSubBatch * nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  false,
                  true>(arrayW + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayX + threadShift);

    matMulShapeEO<T,
                  nSubBatch,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim * nQuadPointsPerDim,
                  false,
                  true>(arrayX + threadShift,
                        nodalShapeFunctionValuesAtQuadPointsEO.data(),
                        arrayV + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 1,
                 false,
                 true>(arrayV + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayZ + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 false,
                 true>(arrayV + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayY + threadShift);

    matMulGradEO<T,
                 nSubBatch,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim * nQuadPointsPerDim,
                 false,
                 true>(arrayV + threadShift,
                       quadShapeFunctionGradientsAtQuadPointsEO.data(),
                       arrayX + threadShift);

    // batchSize / subBatchSize = 1 for complex, 2 for real
    // nSubBatch = 2 for both
    for (unsigned int iQuad = 0; iQuad < d_nQuadsPerCell; iQuad++)
      {
        unsigned int idx = iQuad * 3 + iCell * 3 * d_nQuadsPerCell;

        arrayW[iQuad * nSubBatch + threadShift] =
          d_VGGAJxW[idx] * arrayX[iQuad * nSubBatch + threadShift] +
          d_VGGAJxW[1 + idx] * arrayY[iQuad * nSubBatch + threadShift] +
          d_VGGAJxW[2 + idx] * arrayZ[iQuad * nSubBatch + threadShift];

        arrayW[1 + iQuad * nSubBatch + threadShift] =
          d_VGGAJxW[idx] * arrayX[1 + iQuad * nSubBatch + threadShift] +
          d_VGGAJxW[1 + idx] * arrayY[1 + iQuad * nSubBatch + threadShift] +
          d_VGGAJxW[2 + idx] * arrayZ[1 + iQuad * nSubBatch + threadShift];

        if constexpr (d_isComplex)
          {
            arrayW[1 + iQuad * nSubBatch + threadShift] +=
              d_KPointJxW[idx] * arrayX[iQuad * nSubBatch + threadShift] +
              d_KPointJxW[1 + idx] * arrayY[iQuad * nSubBatch + threadShift] +
              d_KPointJxW[2 + idx] * arrayZ[iQuad * nSubBatch + threadShift];

            arrayW[iQuad * nSubBatch + threadShift] -=
              (d_KPointJxW[idx] * arrayX[1 + iQuad * nSubBatch + threadShift] +
               d_KPointJxW[1 + idx] *
                 arrayY[1 + iQuad * nSubBatch + threadShift] +
               d_KPointJxW[2 + idx] *
                 arrayZ[1 + iQuad * nSubBatch + threadShift]);
          }
      }

    for (unsigned int iQuad3 = 0; iQuad3 < nQuadPointsPerDim; iQuad3++)
      for (unsigned int iQuad2 = 0; iQuad2 < nQuadPointsPerDim; iQuad2++)
        for (unsigned int iQuad1 = 0; iQuad1 < nQuadPointsPerDim; iQuad1++)
          {
            T temp = quadratureWeights[iQuad1] * quadratureWeights[iQuad2] *
                     quadratureWeights[iQuad3];

            for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
              {
                unsigned int idx =
                  iSubBatch +
                  (iQuad1 + iQuad2 * nQuadPointsPerDim +
                   iQuad3 * nQuadPointsPerDim * nQuadPointsPerDim) *
                    nSubBatch +
                  threadShift;

                arrayX[idx] = temp * arrayX[idx];
                arrayY[idx] = temp * arrayY[idx];
                arrayZ[idx] = temp * arrayZ[idx];
              }
          }

    matMul<T,
           nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim *
             nQuadPointsPerDim,
           3,
           3,
           1,
           false,
           true>(arrayX + threadShift,
                 d_jacobianFactor.data() + iCell * 9,
                 arrayX + threadShift);

    for (unsigned int iQuad = 0; iQuad < d_nQuadsPerCell; iQuad++)
      {
        unsigned int VGGAIdx = iQuad * 3 + iCell * 3 * d_nQuadsPerCell;
        for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
          {
            unsigned int arrayIdx = iSubBatch + iQuad * nSubBatch + threadShift;
            arrayX[arrayIdx] += d_VGGAJxW[VGGAIdx] * arrayV[arrayIdx];
            arrayY[arrayIdx] += d_VGGAJxW[1 + VGGAIdx] * arrayV[arrayIdx];
            arrayZ[arrayIdx] += d_VGGAJxW[2 + VGGAIdx] * arrayV[arrayIdx];
          }
      }

    for (unsigned int iQuad = 0; iQuad < d_nQuadsPerCell; iQuad++)
      for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
        arrayW[iSubBatch + iQuad * nSubBatch + threadShift] +=
          d_VeffJxW[iQuad + iCell * d_nQuadsPerCell] *
          arrayV[iSubBatch + iQuad * nSubBatch + threadShift];

    matMulGradEO<T,
                 nSubBatch,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim * nQuadPointsPerDim,
                 true,
                 false>(arrayX + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 true,
                 false>(arrayY + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulGradEO<T,
                 nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 nQuadPointsPerDim,
                 1,
                 true,
                 false>(arrayZ + threadShift,
                        quadShapeFunctionGradientsAtQuadPointsEO.data(),
                        arrayW + threadShift);

    matMulShapeEO<T,
                  nSubBatch * nQuadPointsPerDim * nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  1,
                  false,
                  false>(arrayW + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayX + threadShift);

    matMulShapeEO<T,
                  nSubBatch * nQuadPointsPerDim,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim,
                  false,
                  false>(arrayX + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayW + threadShift);

    matMulShapeEO<T,
                  nSubBatch,
                  nDofsPerDim,
                  nQuadPointsPerDim,
                  nDofsPerDim * nDofsPerDim,
                  false,
                  false>(arrayW + threadShift,
                         nodalShapeFunctionValuesAtQuadPointsEO.data(),
                         arrayX + threadShift);
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  inline unsigned int
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::getMultiVectorIndex(const unsigned int nodeIdx,
                                                const unsigned int batchIdx)
    const
  {
    return (nodeIdx < d_nOwnedDofs ?
              (nodeIdx + batchIdx * d_nOwnedDofs) :
              ((d_nVectors / batchSize) * d_nOwnedDofs + nodeIdx -
               d_nOwnedDofs + batchIdx * d_nGhostDofs));
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::computeAX(const T scalarHX,
                                      const T scalarY,
                                      const T scalarX)
  {
    /*constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);
    const unsigned int localBlockSize = subBatchSize * nSubBatch * d_nOwnedDofs;
    const unsigned int localSize      = localBlockSize * d_nBatch;
    const unsigned int ghostBlockSize = subBatchSize * nSubBatch * d_nGhostDofs;

    // Batch Loop
    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
      {
        // std::vector<bool> dofEncountered(d_nRelaventDofs, false);

        for (unsigned int idx = 0; idx < nSubBatch * d_nOwnedDofs; idx++)
          YBlock[idx + iBatch * nSubBatch * d_nOwnedDofs] =
            scalarY * YBlock[idx + iBatch * nSubBatch * d_nOwnedDofs] +
            scalarX * XBlock[idx + iBatch * nSubBatch * d_nOwnedDofs];

        d_singleBatchPartitioner->export_to_ghosted_array_start<double>(
          (unsigned int)5,
          dealii::ArrayView<const double>((double *)(XBlock.data()) +
                                            iBatch * localBlockSize,
                                          localBlockSize),
          dealii::ArrayView<double>(tempGhostStorage),
          dealii::ArrayView<double>((double *)(XBlock.data()) + localSize,
                                    ghostBlockSize),
          mpiRequestsGhost);

        d_singleBatchPartitioner->export_to_ghosted_array_finish<double>(
          dealii::ArrayView<double>((double *)(XBlock.data()) + localSize,
                                    ghostBlockSize),
          mpiRequestsGhost);

        // Constraints distribute
        for (unsigned int i = 0; i < d_constrainingNodeBuckets.size(); i++)
          {
            unsigned int iConstrainingBucketSize =
    d_constrainingNodeBuckets[i].size(); unsigned int iConstrainedBucketSize  =
    d_constrainedNodeBuckets[i].size(); double inhomogenity         =
    d_inhomogenityList[i];

            for (unsigned int k = 0; k < iConstrainingBucketSize; k++)
              {
                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainingNodeBuckets[i][k], iBatch);

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) d_constrainingData[iSubBatch + k * nSubBatch] =
                    XBlock[iSubBatch + dofIdx * nSubBatch];
              }

            for (unsigned int j = 0; j < iConstrainedBucketSize; j++)
              {
                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) d_temp[iSubBatch] = inhomogenity;

                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainedNodeBuckets[i][j], iBatch);

                for (unsigned int k = 0; k < iConstrainingBucketSize; k++)
                  {
                    double weight = d_scaledInvSqrtMassWeightMatrixList
                      [i][k + j * iConstrainingBucketSize];

                    for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) d_temp[iSubBatch] += weight * d_constrainingData[iSubBatch + k
    * nSubBatch];
                  }

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) XBlock[iSubBatch + dofIdx * nSubBatch] = d_temp[iSubBatch];
              }
          }

        if (d_hasNonlocalComponents)
          {
            // Cell Loop
            for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
              {
                if (d_ONCVnonLocalOperator->atomSupportInElement(iCell))
                  {
                    // Extraction
                    for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
                      {
                        unsigned int cellDofIdx = iDoF + iCell * d_nDofsPerCell;
                        unsigned int dofIdx =
    d_singleVectorGlobalToLocalMap[cellDofIdx]; unsigned int idx =
                          getMultiVectorIndex(dofIdx, iBatch) * nSubBatch;

                        for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                             iSubBatch++)
                          arrayX[iSubBatch + iDoF * nSubBatch] =
                            d_cellInverseSqrtMassVector[cellDofIdx] *
                            XBlock[iSubBatch + idx];
                      }

                    applyCconjtransOnX(arrayX, iCell, iBatch);
                  }
              }
          }

        if (d_isPseudopotential)
          {
            d_ONCVNonLocalProjectorTimesVectorBlock.setValue(0);
            applyAllReduceOnCconjtransX(true);

            d_ONCVNonLocalProjectorTimesVectorBlock
              .accumulateAddLocallyOwnedBegin();
            d_ONCVNonLocalProjectorTimesVectorBlock
              .accumulateAddLocallyOwnedEnd();
            d_ONCVNonLocalProjectorTimesVectorBlock.updateGhostValuesBegin();
            d_ONCVNonLocalProjectorTimesVectorBlock.updateGhostValuesEnd();

            applyVOnCconjtransX(true);
          }

        // Cell Loop
        for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
          {
            // Extraction
            for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
              {
                unsigned int cellDofIdx = iDoF + iCell * d_nDofsPerCell;
                unsigned int dofIdx     =
    d_singleVectorGlobalToLocalMap[cellDofIdx]; unsigned int idx =
    getMultiVectorIndex(dofIdx, iBatch) * nSubBatch;

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) arrayX[iSubBatch + iDoF * nSubBatch] =
                    d_cellInverseSqrtMassVector[cellDofIdx] *
                    XBlock[iSubBatch + idx];
              }

            if (!d_isLDA)
              evalHXGGA(iCell, iBatch);
            else
              evalHXLDA(iCell, iBatch);

            if (d_hasNonlocalComponents and
                d_ONCVnonLocalOperator->atomSupportInElement(iCell))
              applyCOnVCconjtransX(arrayX, iCell);

            // Assembly
            for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
              {
                unsigned int cellDofIdx = iDoF + iCell * d_nDofsPerCell;
                unsigned int dofIdx     =
    d_singleVectorGlobalToLocalMap[cellDofIdx]; unsigned int idx =
    getMultiVectorIndex(dofIdx, iBatch) * nSubBatch;

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) YBlock[iSubBatch + idx] += scalarHX *
    d_cellInverseSqrtMassVector[cellDofIdx] * arrayX[iSubBatch + iDoF *
    nSubBatch];
              }
          }

        // Constraints distribute transpose
        for (unsigned int i = 0; i < d_constrainedNodeBuckets.size(); i++)
          {
            unsigned int iConstrainingBucketSize =
    d_constrainingNodeBuckets[i].size(); unsigned int iConstrainedBucketSize  =
    d_constrainedNodeBuckets[i].size();

            for (unsigned int k = 0; k < iConstrainedBucketSize; k++)
              {
                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainedNodeBuckets[i][k], iBatch);

                if (iConstrainingBucketSize > 0)
                  for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) d_constrainedData[iSubBatch + k * nSubBatch] = YBlock[iSubBatch
    + dofIdx * nSubBatch];

                std::memset((double *)(YBlock.data()) +
                              dofIdx * subBatchSize * nSubBatch,
                            0,
                            subBatchSize * nSubBatch * sizeof(double));

                std::memset((double *)(XBlock.data()) +
                              dofIdx * subBatchSize * nSubBatch,
                            0,
                            subBatchSize * nSubBatch * sizeof(double));
              }

            for (unsigned int j = 0; j < iConstrainingBucketSize; j++)
              {
                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainingNodeBuckets[i][j], iBatch);

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) d_temp[iSubBatch] = YBlock[iSubBatch + dofIdx * nSubBatch];

                for (unsigned int k = 0; k < iConstrainedBucketSize; k++)
                  {
                    double weight = d_scaledInvSqrtMassWeightMatrixList
                      [i][j + k * iConstrainingBucketSize];

                    for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) d_temp[iSubBatch] += weight * d_constrainedData[iSubBatch + k *
    nSubBatch];
                  }

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
    iSubBatch++) YBlock[iSubBatch + dofIdx * nSubBatch] = d_temp[iSubBatch];
              }
          }

        d_singleBatchPartitioner->import_from_ghosted_array_start(
          dealii::VectorOperation::add,
          0,
          dealii::ArrayView<double>((double *)(YBlock.data()) + localSize,
                                    ghostBlockSize),
          dealii::ArrayView<double>(tempCompressStorage),
          mpiRequestsCompress);

        d_singleBatchPartitioner->import_from_ghosted_array_finish(
          dealii::VectorOperation::add,
          dealii::ArrayView<const double>(tempCompressStorage),
          dealii::ArrayView<double>((double *)(YBlock.data()) +
                                      iBatch * localBlockSize,
                                    localBlockSize),
          dealii::ArrayView<double>((double *)(YBlock.data()) + localSize,
                                    ghostBlockSize),
          mpiRequestsCompress);
      }

    // Zero out ghosts
    std::memset((double *)(XBlock.data()) + localSize,
                0,
                ghostBlockSize * sizeof(double));
    std::memset((double *)(YBlock.data()) + localSize,
                0,
                ghostBlockSize * sizeof(double)); //*/
  }


  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::computeAXCheby(const T scalarHX,
                                           const T scalarY,
                                           const T scalarX)
  {
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);
    const unsigned int localBlockSize = subBatchSize * nSubBatch * d_nOwnedDofs;
    const unsigned int localSize      = localBlockSize * d_nBatch;
    const unsigned int ghostBlockSize = subBatchSize * nSubBatch * d_nGhostDofs;
    const unsigned int ghostSize      = ghostBlockSize * d_nBatch;

    if (d_isPseudopotential)
      d_ONCVNonLocalProjectorTimesVectorBlock.setValue(0);

    // Batch Loop
    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
      {
        // std::vector<bool> dofEncountered(d_nRelaventDofs, false);

        if (d_hasNonlocalComponents)
          for (auto &i : d_sphericalFnTimesWavefunMatrix)
            std::memset((T *)(i.second.data()),
                        0,
                        i.second.size() * subBatchSize * sizeof(T));

        d_singleBatchPartitioner->export_to_ghosted_array_start<T>(
          (unsigned int)5,
          dealii::ArrayView<const T>((T *)(XBlock.data()) +
                                       iBatch * localBlockSize,
                                     localBlockSize),
          dealii::ArrayView<T>(tempGhostStorage),
          dealii::ArrayView<T>((T *)(XBlock.data()) + localSize +
                                 iBatch * ghostBlockSize,
                               ghostBlockSize),
          mpiRequestsGhost);

        d_singleBatchPartitioner->export_to_ghosted_array_finish<T>(
          dealii::ArrayView<T>((T *)(XBlock.data()) + localSize +
                                 iBatch * ghostBlockSize,
                               ghostBlockSize),
          mpiRequestsGhost);

        // Constraints distribute
#pragma omp parallel for num_threads(d_nOMPThreads)
        for (unsigned int i = 0; i < d_constrainingNodeBuckets.size(); i++)
          {
            unsigned int iConstrainingBucketSize =
              d_constrainingNodeBuckets[i].size();
            unsigned int iConstrainedBucketSize =
              d_constrainedNodeBuckets[i].size();
            T inhomogenity = d_inhomogenityList[i];

            for (unsigned int k = 0; k < iConstrainingBucketSize; k++)
              {
                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainingNodeBuckets[i][k], iBatch);

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  d_constrainingData[iSubBatch + k * nSubBatch] =
                    XBlock[iSubBatch + dofIdx * nSubBatch];
              }

            for (unsigned int j = 0; j < iConstrainedBucketSize; j++)
              {
                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  d_temp[iSubBatch] = inhomogenity;

                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainedNodeBuckets[i][j], iBatch);

                for (unsigned int k = 0; k < iConstrainingBucketSize; k++)
                  {
                    T weight = d_scaledInvMassWeightMatrixList
                      [i][k + j * iConstrainingBucketSize];

                    for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                         iSubBatch++)
                      d_temp[iSubBatch] +=
                        weight * d_constrainingData[iSubBatch + k * nSubBatch];
                  }

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  XBlock[iSubBatch + dofIdx * nSubBatch] = d_temp[iSubBatch];
              }
          }

#pragma omp parallel for num_threads(d_nOMPThreads)
        for (unsigned int idx = 0; idx < nSubBatch * d_nOwnedDofs; idx++)
          YBlock[idx + iBatch * nSubBatch * d_nOwnedDofs] =
            scalarY * YBlock[idx + iBatch * nSubBatch * d_nOwnedDofs] +
            scalarX * XBlock[idx + iBatch * nSubBatch * d_nOwnedDofs];

          // Set zero constraints YBlock
#pragma omp parallel for num_threads(d_nOMPThreads)
        for (unsigned int i = 0; i < d_constrainedNodeBuckets.size(); i++)
          {
            unsigned int iConstrainedBucketSize =
              d_constrainedNodeBuckets[i].size();

            for (unsigned int k = 0; k < iConstrainedBucketSize; k++)
              {
                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainedNodeBuckets[i][k], iBatch);

                std::memset((T *)(YBlock.data() + dofIdx * nSubBatch),
                            0,
                            nSubBatch * subBatchSize * sizeof(T));
              }
          }

// Cell Loop
#pragma omp parallel for num_threads(d_nOMPThreads)
        for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
          {
            unsigned int threadShift =
              omp_get_thread_num() * nSubBatch * d_nQuadsPerCell *
              ((d_isComplex or !d_isLDA or !d_isGammPoint) ? 5 : 4);

            // Extraction
            for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
              {
                unsigned int dofIdx =
                  d_singleVectorGlobalToLocalMap[iDoF + iCell * d_nDofsPerCell];

                unsigned int idx =
                  getMultiVectorIndex(dofIdx, iBatch) * nSubBatch;

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  arrayX[iSubBatch + iDoF * nSubBatch + threadShift] =
                    d_cellInverseMassVector[iDoF + iCell * d_nDofsPerCell] *
                    XBlock[iSubBatch + idx];
              }

            switch (d_operator)
              {
                case Stiffness:
                  evalHXStiffness(iCell);
                  break;

                case LDA:
                  evalHXLDA(iCell);
                  break;

                case GGA:
                  evalHXGGA(iCell);
                  break;
              }

// Assembly
#pragma omp critical(AXCheby_Assembly)
            for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
              {
                unsigned int dofIdx =
                  d_singleVectorGlobalToLocalMap[iDoF + iCell * d_nDofsPerCell];
                unsigned int idx =
                  getMultiVectorIndex(dofIdx, iBatch) * nSubBatch;

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  YBlock[iSubBatch + idx] +=
                    scalarHX *
                    arrayX[iSubBatch + iDoF * nSubBatch + threadShift];
              }
          }

        if (d_isPseudopotential)
          applyAllReduceOnCconjtransX(iBatch, true);
      }

    if (d_isPseudopotential)
      {
        d_ONCVNonLocalProjectorTimesVectorBlock
          .accumulateAddLocallyOwnedBegin();
        d_ONCVNonLocalProjectorTimesVectorBlock.accumulateAddLocallyOwnedEnd();
        d_ONCVNonLocalProjectorTimesVectorBlock.updateGhostValuesBegin();
        d_ONCVNonLocalProjectorTimesVectorBlock.updateGhostValuesEnd();

        applyVOnCconjtransX(true);
      }

    // Cell Loop
    if (d_hasNonlocalComponents)
      {
#pragma omp parallel for num_threads(d_nOMPThreads)
        for (unsigned int iCell = 0; iCell < d_nCells; iCell++)
          {
            if (d_ONCVnonLocalOperator->atomSupportInElement(iCell))
              {
                unsigned int threadShift =
                  omp_get_thread_num() * nSubBatch * d_nBatch * d_nDofsPerCell;

                std::memset((T *)(tempCellBlockNonLocal.data() + threadShift),
                            0,
                            nSubBatch * d_nBatch * d_nDofsPerCell *
                              subBatchSize * sizeof(T));

                applyCOnVCconjtransX(tempCellBlockNonLocal.data() + threadShift,
                                     iCell);

                // Assembly
                if constexpr (d_isComplex)
                  {
                    T *__restrict__ YBlockPtr = (T *)(YBlock.data());

                    const T *__restrict__ tempCellBlockNonLocalPtr =
                      (T *)(tempCellBlockNonLocal.data() + threadShift);

#pragma omp critical(AXCheby_Assembly)
                    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
                      for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
                        {
                          unsigned int dofIdx =
                            d_singleVectorGlobalToLocalMap[iDoF +
                                                           iCell *
                                                             d_nDofsPerCell];
                          unsigned int idx =
                            getMultiVectorIndex(dofIdx, iBatch) * nSubBatch;

                          for (unsigned int iSIMD = 0; iSIMD < subBatchSize;
                               iSIMD++)
                            for (unsigned int iComplex = 0; iComplex < 2;
                                 iComplex++)
                              YBlockPtr[iSIMD +
                                        (iComplex + idx) * subBatchSize] +=
                                scalarHX *
                                tempCellBlockNonLocalPtr[iComplex + iSIMD * 2 +
                                                         (iBatch * nSubBatch +
                                                          iDoF * nSubBatch *
                                                            d_nBatch) *
                                                           subBatchSize];
                        }
                  }
                else
                  {
#pragma omp critical(AXCheby_Assembly)
                    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
                      for (unsigned int iDoF = 0; iDoF < d_nDofsPerCell; iDoF++)
                        {
                          unsigned int dofIdx =
                            d_singleVectorGlobalToLocalMap[iDoF +
                                                           iCell *
                                                             d_nDofsPerCell];
                          unsigned int idx =
                            getMultiVectorIndex(dofIdx, iBatch) * nSubBatch;

                          for (unsigned int iSubBatch = 0;
                               iSubBatch < nSubBatch;
                               iSubBatch++)
                            YBlock[iSubBatch + idx] +=
                              scalarHX *
                              tempCellBlockNonLocal
                                [iSubBatch + iBatch * nSubBatch +
                                 iDoF * nSubBatch * d_nBatch + threadShift];
                        }
                  }
              }
          }
      }

    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
      {
        // Constraints distribute transpose
#pragma omp parallel for num_threads(d_nOMPThreads)
        for (unsigned int i = 0; i < d_constrainedNodeBuckets.size(); i++)
          {
            unsigned int iConstrainingBucketSize =
              d_constrainingNodeBuckets[i].size();
            unsigned int iConstrainedBucketSize =
              d_constrainedNodeBuckets[i].size();

            for (unsigned int k = 0; k < iConstrainedBucketSize; k++)
              {
                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainedNodeBuckets[i][k], iBatch);

                if (iConstrainingBucketSize > 0)
                  for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                       iSubBatch++)
                    d_constrainedData[iSubBatch + k * nSubBatch] =
                      YBlock[iSubBatch + dofIdx * nSubBatch];

                std::memset((T *)(YBlock.data() + dofIdx * nSubBatch),
                            0,
                            nSubBatch * subBatchSize * sizeof(T));

                std::memset((T *)(XBlock.data() + dofIdx * nSubBatch),
                            0,
                            nSubBatch * subBatchSize * sizeof(T));
              }

            for (unsigned int j = 0; j < iConstrainingBucketSize; j++)
              {
                unsigned int dofIdx =
                  getMultiVectorIndex(d_constrainingNodeBuckets[i][j], iBatch);

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  d_temp[iSubBatch] = YBlock[iSubBatch + dofIdx * nSubBatch];

                for (unsigned int k = 0; k < iConstrainedBucketSize; k++)
                  {
                    T weight =
                      d_weightMatrixList[i][j + k * iConstrainingBucketSize];

                    for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                         iSubBatch++)
                      d_temp[iSubBatch] +=
                        weight * d_constrainedData[iSubBatch + k * nSubBatch];
                  }

                for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch;
                     iSubBatch++)
                  YBlock[iSubBatch + dofIdx * nSubBatch] = d_temp[iSubBatch];
              }
          }

        d_singleBatchPartitioner->import_from_ghosted_array_start(
          dealii::VectorOperation::add,
          0,
          dealii::ArrayView<T>((T *)(YBlock.data()) + localSize +
                                 iBatch * ghostBlockSize,
                               ghostBlockSize),
          dealii::ArrayView<T>(tempCompressStorage),
          mpiRequestsCompress);

        d_singleBatchPartitioner->import_from_ghosted_array_finish(
          dealii::VectorOperation::add,
          dealii::ArrayView<const T>(tempCompressStorage),
          dealii::ArrayView<T>((T *)(YBlock.data()) + iBatch * localBlockSize,
                               localBlockSize),
          dealii::ArrayView<T>((T *)(YBlock.data()) + localSize +
                                 iBatch * ghostBlockSize,
                               ghostBlockSize),
          mpiRequestsCompress);
      }

    // Zero out ghosts
    std::memset((T *)(XBlock.data()) + localSize, 0, ghostSize * sizeof(T));
    std::memset((T *)(YBlock.data()) + localSize, 0, ghostSize * sizeof(T));

    // d_mpiCommunicatorP2P->updateGhostValues(src, 1);
  }

  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::overlapMatrixTimesX(const T scalarOX,
                                                const T scalarY,
                                                const T scalarX,
                                                const bool
                                                  useApproximateMatrixEntries)
  {
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);
    const unsigned int localBlockSize = subBatchSize * nSubBatch * d_nOwnedDofs;
    const unsigned int localSize      = localBlockSize * d_nBatch;
    const unsigned int ghostBlockSize = subBatchSize * nSubBatch * d_nGhostDofs;

    // Batch Loop
    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
      for (unsigned int iDoF = 0; iDoF < d_nOwnedDofs; iDoF++)
        for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
          YBlock[iSubBatch + iDoF * nSubBatch +
                 iBatch * nSubBatch * d_nOwnedDofs] =
            scalarY * YBlock[iSubBatch + iDoF * nSubBatch +
                             iBatch * nSubBatch * d_nOwnedDofs] +
            (scalarX +
             scalarOX * d_basisOperationsPtrHost->massVectorBasisData()[iDoF]) *
              XBlock[iSubBatch + iDoF * nSubBatch +
                     iBatch * nSubBatch * d_nOwnedDofs];
  }

  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  void
  MatrixFree<T,
             memorySpace,
             nDofsPerDim,
             nQuadPointsPerDim,
             batchSize,
             subBatchSize>::
    overlapInverseMatrixTimesX(const T    scalarOinvX,
                               const T    scalarY,
                               const T    scalarX,
                               const bool useApproximateMatrixEntries)
  {
    constexpr unsigned int nSubBatch =
      (d_isComplex ? 2 : 1) * (batchSize / subBatchSize);
    const unsigned int localBlockSize = subBatchSize * nSubBatch * d_nOwnedDofs;
    const unsigned int localSize      = localBlockSize * d_nBatch;
    const unsigned int ghostBlockSize = subBatchSize * nSubBatch * d_nGhostDofs;

    // Batch Loop
    for (unsigned int iBatch = 0; iBatch < d_nBatch; iBatch++)
      for (unsigned int iDoF = 0; iDoF < d_nOwnedDofs; iDoF++)
        for (unsigned int iSubBatch = 0; iSubBatch < nSubBatch; iSubBatch++)
          YBlock[iSubBatch + iDoF * nSubBatch +
                 iBatch * nSubBatch * d_nOwnedDofs] =
            scalarY * YBlock[iSubBatch + iDoF * nSubBatch +
                             iBatch * nSubBatch * d_nOwnedDofs] +
            (scalarX +
             scalarOinvX *
               d_basisOperationsPtrHost->inverseMassVectorBasisData()[iDoF]) *
              XBlock[iSubBatch + iDoF * nSubBatch +
                     iBatch * nSubBatch * d_nOwnedDofs];
  }

#include "MatrixFree.inst.cc"

} // namespace dftfe
