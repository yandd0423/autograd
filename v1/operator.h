//
// Created by JasonYan on 2026/12/20.
//

#ifndef AUTOGRAD_OPERATOR_H
#define AUTOGRAD_OPERATOR_H

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "matrix.h"

class Operator;

using OpPtr = std::shared_ptr<Operator>;

class Operator {
  friend class AutoGrad;

 protected:
  std::vector<OpPtr> inputs;
  Matrix value_;
  bool has_value_ = false;
  Matrix grad_;
  bool has_grad_ = false;

 public:
  explicit Operator(const std::vector<OpPtr> &inputs = {}) : inputs(inputs) {
    for (const auto &p : inputs)
      assert(p != nullptr);
  }
  virtual ~Operator() = default;

  const std::vector<OpPtr> &Inputs() const { return inputs; }

  [[nodiscard]] Matrix grad() const {
    assert(has_grad_);
    return grad_;
  }

  void set_grad(const Matrix &v) {
    grad_ = v;
    has_grad_ = true;
  }

  Matrix value() {
    if (has_value_)
      return value_;

    value_ = compute();
    has_value_ = true;
    return value_;
  }

 protected:
  virtual Matrix compute() = 0;

 private:
  virtual bool is_input() const { return false; }

  void invalidate_value() {
    assert(!is_input());
    has_value_ = false;
  }

  void clear_grad() { has_grad_ = false; }

  virtual std::vector<Matrix> gradient(const Matrix &out_grad) = 0;
};

class Input final : public Operator {
 public:
  explicit Input(const Matrix &v) {
    value_ = v;
    has_value_ = true;
  }

  explicit Input(Matrix &&v) {
    value_ = std::move(v);
    has_value_ = true;
  }

  void set_value(const Matrix &v) {
    value_ = v;
    has_value_ = true;
    has_grad_ = false;
  }

 private:
  Matrix compute() override { throw std::runtime_error("Input always has a value!"); }

  std::vector<Matrix> gradient(const Matrix &out_grad) override { throw std::runtime_error("叶子节点不会走反传"); }

  bool is_input() const override { return true; }
};

class ReLU final : public Operator {
 public:
  explicit ReLU(const OpPtr &v) : Operator({v}) {}

 private:
  Matrix compute() override {
    const auto &x = inputs[0]->value();
    Matrix result(x);
    for (auto &v : result.data())
      if (v < 0)
        v = 0;
    return result;
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    auto grad = value();
    assert(grad.rows() == out_grad.rows() && grad.cols() == out_grad.cols());
    for (std::size_t i = 0; i < grad.data().size(); ++i) {
      if (grad.data()[i] > 0)
        grad.data()[i] = out_grad.data()[i];
      else
        grad.data()[i] = 0;
    }

    return {grad};
  }
};

class MatMul final : public Operator {
 public:
  MatMul(const OpPtr &x, const OpPtr &y) : Operator({x, y}) {}

 private:
  Matrix compute() override { return inputs[0]->value() * inputs[1]->value(); }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    const auto &x = inputs[0]->value();
    const auto &y = inputs[1]->value();
    return {out_grad * y.transpose(), x.transpose() * out_grad};
  }
};

class Add final : public Operator {
 public:
  Add(const OpPtr &x, const OpPtr &y) : Operator({x, y}) {}

 private:
  Matrix compute() override { return inputs[0]->value() + inputs[1]->value(); }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    const auto &v = value();
    assert(out_grad.rows() == v.rows() && out_grad.cols() == v.cols());
    return {out_grad, out_grad};
  }
};

class Sub final : public Operator {
 public:
  Sub(const OpPtr &x, const OpPtr &y) : Operator({x, y}) {}

 private:
  Matrix compute() override { return inputs[0]->value() - inputs[1]->value(); }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    const auto &v = value();
    assert(out_grad.rows() == v.rows() && out_grad.cols() == v.cols());
    return {out_grad, -out_grad};
  }
};

using Targets = std::vector<std::size_t>;

class CrossEntropyLoss final : public Operator {
  Targets targets_;

 public:
  CrossEntropyLoss(const OpPtr &x, const Targets &targets) : Operator({x}), targets_(targets) {}

  void set_targets(const Targets &targets) { targets_ = targets; }

 private:
  Matrix compute() override {
    const auto &x = inputs[0]->value();
    assert(x.rows() == targets_.size() && x.cols() > 0);
    dtype loss_sum = 0;
    for (std::size_t r = 0; r < x.rows(); ++r) {
      dtype row_max = -std::numeric_limits<dtype>::infinity();
      dtype exps_sum = 0;
      for (std::size_t c = 0; c < x.cols(); ++c) {
        const auto v = x.data()[r * x.cols() + c];
        row_max = std::max(row_max, v);
      }
      for (std::size_t c = 0; c < x.cols(); ++c) {
        const auto v = x.data()[r * x.cols() + c];
        exps_sum += std::exp(v - row_max);
      }

      const auto v = x.data()[r * x.cols() + targets_[r]];
      loss_sum -= (v - row_max) - std::log(exps_sum);
    }
    return Matrix(loss_sum / static_cast<dtype>(x.rows()));
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    assert(out_grad.rows() == 1 && out_grad.cols() == 1);

    const auto &x = inputs[0]->value();
    const std::size_t rows = x.rows();
    const std::size_t cols = x.cols();
    assert(rows == targets_.size() && cols > 0);

    const dtype scale = out_grad / static_cast<dtype>(rows);
    Matrix grad(rows, cols);

    for (std::size_t r = 0; r < rows; ++r) {
      const auto target = targets_[r];
      assert(target < cols);

      dtype row_max = -std::numeric_limits<dtype>::infinity();
      for (std::size_t c = 0; c < cols; ++c) {
        row_max = std::max(row_max, x.data()[r * cols + c]);
      }

      dtype exps_sum = 0;
      for (std::size_t c = 0; c < cols; ++c) {
        const dtype e = std::exp(x.data()[r * cols + c] - row_max);
        grad.data()[r * cols + c] = e;
        exps_sum += e;
      }

      const dtype inv_sum = 1 / exps_sum;
      for (std::size_t c = 0; c < cols; ++c) {
        auto &v = grad.data()[r * cols + c];
        const dtype prob = v * inv_sum;
        const dtype indicator = target == c ? 1 : 0;
        v = scale * (prob - indicator);
      }
    }

    return {grad};
  }
};

class Broadcast final : public Operator {
  std::size_t target_rows_;
  std::size_t target_cols_;
  OpPtr shape_ref_;  // 可选：动态跟随时参考 XW 的形状

 public:
  Broadcast(const OpPtr &x, const std::size_t target_rows, const std::size_t target_cols)
      : Operator({x}), target_rows_(target_rows), target_cols_(target_cols) {}

  Broadcast(const OpPtr &x, const OpPtr &shape_ref)
      : Operator({x, shape_ref}), target_rows_(0), target_cols_(0), shape_ref_(shape_ref) {}

 private:
  std::pair<std::size_t, std::size_t> target_shape() {
    if (shape_ref_ != nullptr) {
      const auto &ref_v = shape_ref_->value();
      return {ref_v.rows(), ref_v.cols()};
    }
    return {target_rows_, target_cols_};
  }

  Matrix compute() override {
    const auto &x = inputs[0]->value();
    const auto [rows, cols] = target_shape();
    assert(rows >= x.rows() && cols >= x.cols());
    assert((x.rows() == rows || x.rows() == 1) && (x.cols() == cols || x.cols() == 1));

    Matrix out(rows, cols);
    for (std::size_t r = 0; r < rows; ++r) {
      const std::size_t sr = (x.rows() == 1) ? 0 : r;
      for (std::size_t c = 0; c < cols; ++c) {
        const std::size_t sc = (x.cols() == 1) ? 0 : c;
        out.data()[r * cols + c] = x.data()[sr * x.cols() + sc];
      }
    }
    return out;
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    const auto &x = inputs[0]->value();
    const auto [rows, cols] = target_shape();
    assert(out_grad.rows() == rows && out_grad.cols() == cols);

    Matrix gx(x.rows(), x.cols());
    for (std::size_t r = 0; r < rows; ++r) {
      const std::size_t sr = (x.rows() == 1) ? 0 : r;
      for (std::size_t c = 0; c < cols; ++c) {
        const std::size_t sc = (x.cols() == 1) ? 0 : c;
        gx.data()[sr * x.cols() + sc] += out_grad.data()[r * cols + c];
      }
    }

    if (shape_ref_ != nullptr) {
      // shape_ref_ 只提供形状信息，不参与梯度反传
      return {gx, Matrix(shape_ref_->value().rows(), shape_ref_->value().cols())};
    }
    return {gx};
  }
};

class MaxPool2D final : public Operator {
  std::size_t kernel_size_;
  std::size_t stride_;
  std::size_t in_rows_ = 0;
  std::size_t in_cols_ = 0;
  std::size_t out_rows_ = 0;
  std::size_t out_cols_ = 0;
  std::vector<std::pair<std::size_t, std::size_t>> max_positions_;

 public:
  MaxPool2D(const OpPtr &x, std::size_t kernel_size, std::size_t stride)
      : Operator({x}), kernel_size_(kernel_size), stride_(stride) {
    assert(kernel_size_ > 0 && stride_ > 0);
  }

  explicit MaxPool2D(const OpPtr &x, std::size_t kernel_size) : MaxPool2D(x, kernel_size, kernel_size) {}

  Matrix compute() override {
    const auto &X = inputs[0]->value();
    in_rows_ = X.rows();
    in_cols_ = X.cols();
    assert(in_rows_ >= kernel_size_ && in_cols_ >= kernel_size_);

    out_rows_ = (in_rows_ - kernel_size_) / stride_ + 1;
    out_cols_ = (in_cols_ - kernel_size_) / stride_ + 1;

    Matrix out(out_rows_, out_cols_);
    max_positions_.resize(out_rows_ * out_cols_);

    for (std::size_t i = 0; i < out_rows_; ++i) {
      for (std::size_t j = 0; j < out_cols_; ++j) {
        const std::size_t base_r = i * stride_;
        const std::size_t base_c = j * stride_;
        std::size_t best_r = base_r;
        std::size_t best_c = base_c;
        dtype max_val = X[base_r, base_c];

        for (std::size_t r = 0; r < kernel_size_; ++r) {
          for (std::size_t c = 0; c < kernel_size_; ++c) {
            const std::size_t cur_r = base_r + r;
            const std::size_t cur_c = base_c + c;
            const dtype v = X[cur_r, cur_c];
            if (v > max_val) {
              max_val = v;
              best_r = cur_r;
              best_c = cur_c;
            }
          }
        }

        out[i, j] = max_val;
        max_positions_[i * out_cols_ + j] = {best_r, best_c};
      }
    }
    return out;
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    assert(out_grad.rows() == out_rows_ && out_grad.cols() == out_cols_);
    Matrix in_grad(in_rows_, in_cols_);
    for (std::size_t i = 0; i < out_rows_; ++i) {
      for (std::size_t j = 0; j < out_cols_; ++j) {
        const auto [r, c] = max_positions_[i * out_cols_ + j];
        in_grad[r, c] += out_grad[i, j];
      }
    }
    return {in_grad};
  }
};

// ___________________________________ Operator Factory ___________________________________ //

OpPtr input(Matrix &&m) { return std::make_shared<Input>(std::move(m)); }

OpPtr input(const Matrix &m) { return std::make_shared<Input>(m); }

OpPtr relu(const OpPtr &x) {
  assert(x != nullptr);
  return std::make_shared<ReLU>(x);
}

OpPtr matmul(const OpPtr &x, const OpPtr &y) {
  assert(x != nullptr && y != nullptr);
  return std::make_shared<MatMul>(x, y);
}

OpPtr add(const OpPtr &x, const OpPtr &y) {
  assert(x != nullptr && y != nullptr);
  return std::make_shared<Add>(x, y);
}

OpPtr sub(const OpPtr &x, const OpPtr &y) {
  assert(x != nullptr && y != nullptr);
  return std::make_shared<Sub>(x, y);
}

OpPtr cross_entropy_loss(const OpPtr &x, const Targets &targets) {
  assert(x != nullptr);
  return std::make_shared<CrossEntropyLoss>(x, targets);
}

OpPtr broadcast(const OpPtr &x, const OpPtr &shape_ref) {
  assert(x != nullptr && shape_ref != nullptr);
  return std::make_shared<Broadcast>(x, shape_ref);
}

OpPtr max_pool2d(const OpPtr &x, const std::size_t kernel_size, const std::size_t stride) {
  assert(x != nullptr);
  return std::make_shared<MaxPool2D>(x, kernel_size, stride);
}

// ___________________________________ Layer ___________________________________ //

struct Linear {
  std::shared_ptr<Input> W;
  std::shared_ptr<Input> b;

  Linear(Matrix w_init, Matrix b_init)
      : W(std::make_shared<Input>(std::move(w_init))), b(std::make_shared<Input>(std::move(b_init))) {
    assert(b->value().rows() == 1 && b->value().cols() == W->value().cols());
  }

  OpPtr forward(const OpPtr &x) const {
    assert(x != nullptr);
    const auto xw = matmul(x, W);
    return add(xw, broadcast(b, xw));
  }
};

// _________________________________ Operator Factory End _________________________________ //

#endif  // AUTOGRAD_OPERATOR_H
