// ---------------------------------------------------------------------
//
// Copyright (c) 2017-2022  The Regents of the University of Michigan and DFT-FE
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


#ifndef MatrixFreeBase_H_
#define MatrixFreeBase_H_
#include <FEBasisOperations.h>

namespace dftfe
{
  /**
   * @brief MatrixFree class template.
   *
   * @author Gourab Panigrahi
   *
   */
  template <typename T, dftfe::utils::MemorySpace memorySpace>
  class MatrixFreeBase
  {
  public:
    typedef std::conditional_t<
      std::is_same_v<dataTypes::number, std::complex<double>>,
      std::complex<T>,
      T>
      DataType;

    virtual ~MatrixFreeBase(){};

    /**
     * @brief reinitialize data structures for matrixfree
     *
     */
    virtual void
    init(const unsigned int quadratureID, const bool isGL) = 0;


    /**
     * @brief Compute A matrix multipled by x.
     *
     */
    virtual void
    computeAXCheby(const T scalarHX, const T scalarY, const T scalarX) = 0;


    virtual void
    computeAX(const T scalarHX, const T scalarY, const T scalarX) = 0;


    virtual void
    overlapMatrixTimesX(const T    scalarOX,
                        const T    scalarY,
                        const T    scalarX,
                        const bool useApproximateMatrixEntries = true) = 0;


    virtual void
    overlapInverseMatrixTimesX(
      const T    scalarOinvX,
      const T    scalarY,
      const T    scalarX,
      const bool useApproximateMatrixEntries = true) = 0;


    virtual void
    setVJxW(dftfe::utils::MemoryStorage<double, memorySpace> &VeffJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &VeffExtPotJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &VGGAJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &KPointJxW,
            const double                                      kSquareTimesHalf,
            const unsigned int                                kPointIndex) = 0;


    virtual void
    reshapeGlobalToBlock(dataTypes::number *eigenVector,
                         unsigned int       totalNumberWaveFunctions,
                         bool               isXBlock = true,
                         bool               CVtoBCV  = true) = 0;


    virtual void
    reshapeBlockToBlock(DataType *src,
                        bool      isXBlock = true,
                        bool      CVtoBCV  = true) = 0;


    virtual void
    reshapeBlockToTempBlock(dataTypes::number *src, bool CVtoBCV = true) = 0;


    virtual void
    ApaBD(double *eigenValuesFiltered, T alpha) = 0;


    virtual void
    computeResidual(std::vector<T> &      residualNormSquare,
                    const std::vector<T> &eigenValues,
                    unsigned int          jvec) = 0;


    virtual void
    swap() = 0;


    virtual void
    print() = 0;


    virtual void
    setZero() = 0;


    virtual void
    destroyJITKernels() = 0;
  };

} // namespace dftfe
#endif // MatrixFreeBase_H_
