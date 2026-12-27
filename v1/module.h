//
// Created by JasonYan on 2026/12/28.
//

#ifndef AUTOGRAD_MODEL_H
#define AUTOGRAD_MODEL_H

#include "matrix.h"

class Module {
 public:
  virtual OpPtr forward(const Matrix &X) = 0;
};

#endif  // AUTOGRAD_MODEL_H
