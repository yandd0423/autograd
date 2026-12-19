//
// Created by JasonYan on 2026/12/19.
//

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using dtype = float;

bool approx_equal(const dtype x, const dtype y, const dtype abs_tol = 1e-4f, const dtype rel_tol = 1e-3f) {
  const dtype diff = std::abs(x - y);
  const dtype scale = std::max(std::abs(x), std::abs(y));
  return diff <= std::max(abs_tol, rel_tol * scale);
}

class Matrix {
  friend std::ostream &operator<<(std::ostream &os, const Matrix &m);

  std::size_t rows_;
  std::size_t cols_;
  std::vector<dtype> data_;

 public:
  explicit Matrix(const std::size_t n = 0) : rows_{n}, cols_{n}, data_(rows_ * cols_) {}

  Matrix(const std::size_t rows, const std::size_t cols) : rows_{rows}, cols_{cols}, data_(rows_ * cols_) {}

  Matrix(std::vector<dtype> &&data, const std::size_t rows, const std::size_t cols)
      : rows_{rows}, cols_{cols}, data_{std::move(data)} {
    assert(data_.size() == rows_ * cols_);
  }

  Matrix(std::vector<dtype> &&data, const std::size_t n) : rows_{n}, cols_{n}, data_{std::move(data)} {
    assert(data_.size() == rows_ * cols_);
  }

  Matrix(const Matrix &) = default;
  Matrix(Matrix &&) = default;
  Matrix &operator=(const Matrix &) = default;
  Matrix &operator=(Matrix &&) = default;

  Matrix operator+(const Matrix &m) const {
    assert(m.rows_ == rows_ && m.cols_ == cols_);
    Matrix result(*this);
    result += m;
    return result;
  }

  Matrix operator-(const Matrix &m) const {
    assert(m.rows_ == rows_ && m.cols_ == cols_);
    Matrix result(*this);
    result -= m;
    return result;
  }

  Matrix operator-() const {
    Matrix result(*this);
    for (auto &v : result.data())
      v = -v;
    return result;
  }

  Matrix &operator+=(const Matrix &m) {
    assert(m.rows_ == rows_ && m.cols_ == cols_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
      data_[i] += m.data_[i];
    }
    return *this;
  }

  Matrix &operator-=(const Matrix &m) {
    assert(m.rows_ == rows_ && m.cols_ == cols_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
      data_[i] -= m.data_[i];
    }
    return *this;
  }

  Matrix operator*(const Matrix &m) const {
    assert(cols_ == m.rows_);
    Matrix result(rows_, m.cols_);
    for (std::size_t row = 0; row < result.rows_; ++row) {
      for (std::size_t col = 0; col < result.cols_; ++col) {
        for (std::size_t k = 0; k < cols_; ++k)
          result.data_[row * result.cols_ + col] += data_[row * cols_ + k] * m.data_[k * m.cols_ + col];
      }
    }
    return result;
  }

  bool operator==(const Matrix &m) const {
    if (rows_ != m.rows_ || cols_ != m.cols_)
      return false;

    for (std::size_t i = 0; i < data_.size(); ++i) {
      if (!approx_equal(data_[i], m.data_[i])) {
        return false;
      }
    }
    return true;
  }

  Matrix transpose() const {
    Matrix result(cols_, rows_);
    for (std::size_t r = 0; r < result.rows_; ++r)
      for (std::size_t c = 0; c < result.cols_; ++c)
        result.data_[r * result.cols_ + c] = data_[c * cols_ + r];
    return result;
  }

  std::size_t rows() const { return rows_; }
  std::size_t cols() const { return cols_; }

  const std::vector<dtype> &data() const { return data_; }
  std::vector<dtype> &data() { return data_; }
};

std::ostream &operator<<(std::ostream &os, const Matrix &m) {
  for (std::size_t row = 0; row < m.rows_; ++row) {
    for (std::size_t col = 0; col < m.cols_; ++col) {
      os << m.data_[row * m.cols_ + col] << " ";
    }
    os << std::endl;
  }
  return os;
}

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

class LogSoftmax final : public Operator {
 public:
  LogSoftmax(const OpPtr &x) : Operator({x}) {}

 private:
  Matrix compute() override {
    const auto &x = inputs[0]->value();
    Matrix result(x);

    std::vector<dtype> row_maxes(x.rows());
    std::vector<dtype> exps_sums(x.rows());
    for (std::size_t r = 0; r < x.rows(); ++r) {
      dtype row_max = -std::numeric_limits<dtype>::infinity();
      dtype exps_sum = 0;
      for (std::size_t c = 0; c < x.cols(); ++c) {
        const auto v = x.data()[r * x.cols() + c];
        row_max = std::fmaxf(row_max, v);
      }

      for (std::size_t c = 0; c < x.cols(); ++c) {
        const auto v = x.data()[r * x.cols() + c];
        exps_sum += std::exp(v - row_max);
      }

      row_maxes[r] = row_max;
      exps_sums[r] = exps_sum;
    }

    for (std::size_t r = 0; r < result.rows(); ++r) {
      for (std::size_t c = 0; c < result.cols(); ++c) {
        auto &v = result.data()[r * result.cols() + c];
        v = v - row_maxes[r] - std::log(exps_sums[r]);
      }
    }

    return result;
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override { return {}; }
};

// Negative Log Likelihood Loss
class NLLLoss final : public Operator {
 public:
  NLLLoss(const OpPtr &log_probs, const OpPtr &targets) : Operator({log_probs, targets}) {}

 private:
  Matrix compute() override {
    const auto &log_probs = inputs[0]->value();
    const auto &targets = inputs[1]->value();
    assert(log_probs.rows() == targets.rows() && targets.cols() == 1);
    std::vector<dtype> losses(log_probs.rows());
    dtype losses_sum = 0;
    for (std::size_t r = 0; r < log_probs.rows(); ++r) {
      // TODO: ~~
      const std::size_t c = targets.data()[r];
      losses_sum += -log_probs.data()[r * log_probs.rows() + c];
    }
    const auto v = losses_sum / static_cast<dtype>(log_probs.rows());
    return Matrix(std::vector<dtype>{v}, 1, 1);
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override;
};

class CrossEntropyLoss final : public Operator {};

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

OpPtr log_softmax(const OpPtr &x) {
  assert(x != nullptr);
  return std::make_shared<LogSoftmax>(x);
}

int main(int argc, char *argv[]) {
  const auto A = std::make_shared<Input>(Matrix(std::vector<dtype>{1.0, -1.0, -2.0, 3.0}, 2));
  const auto B = relu(A);
  std::cout << "A:\n" << A->value() << std::endl;
  std::cout << "B:\n" << B->value() << std::endl;

  Matrix x(std::vector<dtype>{1, 2, 3, 4, 5, 6}, 2, 3);
  Matrix y(std::vector<dtype>{1, 2, 3, 4, 5, 6}, 3, 2);
  std::cout << "x:\n" << x << std::endl;
  std::cout << "y:\n" << y << std::endl;
  std::cout << "x * y\n" << x * y << std::endl;
  std::cout << "x.transpose()\n" << x.transpose() << std::endl;
  assert(x.transpose().transpose() == x);
  std::cout << "y.transpose()\n" << y.transpose() << std::endl;
  assert(y.transpose().transpose() == y);

  {
    Matrix A(std::vector<dtype>{1.0, 2.0, 3.0, -1.0, 0.0, 1.0, 1000.0, 1001.0, 1002.0, -500.0, -499.5, -499.0}, 4, 3);
    const auto X = std::make_shared<Input>(A);
    Matrix B(std::vector<dtype>{-2.4076, -1.4076, -0.4076, -2.4076, -1.4076, -0.4076, -2.4076, -1.4076, -0.4076,
                                -1.6803, -1.1803, -0.6803},
             4, 3);
    std::cout << "log_softmax:\n" << log_softmax(X)->value() << std::endl;
    assert(log_softmax(X)->value() == B);
  }
}
