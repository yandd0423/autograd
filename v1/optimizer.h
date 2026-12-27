//
// Created by JasonYan on 2026/12/28.
//

#ifndef AUTOGRAD_OPTIMIZER_H
#define AUTOGRAD_OPTIMIZER_H

inline void sgd_step(const std::shared_ptr<Input> &param, const dtype lr) {
  // param <- param - lr * grad
  const Matrix updated = param->value() - lr * param->grad();
  param->set_value(updated);
}

#endif  // AUTOGRAD_OPTIMIZER_H
