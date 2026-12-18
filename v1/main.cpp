//
// Created by JasonYan on 2026/12/19.
//

#include <cassert>
#include <iostream>
#include <memory>
#include <vector>

class Matrix {
  int rows_;
  int cols_;
  std::vector<double> data_;

 public:
  explicit Matrix(const int n = 0) : rows_{n}, cols_{n}, data_(rows_ * cols_) {}

  Matrix(const int rows, const int cols) : rows_{rows}, cols_{cols}, data_(rows_ * cols_) {}

  Matrix(std::vector<double> &&data, const int rows, const int cols)
      : rows_{rows}, cols_{cols}, data_{std::move(data)} {
    assert(data_.size() == rows_ * cols_);
  }

  Matrix(std::vector<double> &&data, const int n) : rows_{n}, cols_{n}, data_{std::move(data)} {
    assert(data_.size() == rows_ * cols_);
  }

  int rows() const { return rows_; }
  int cols() const { return cols_; }

  const std::vector<double> &data() const { return data_; }
  std::vector<double> &data() { return data_; }
};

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
  virtual Matrix compute() const = 0;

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
  Matrix compute() const override { throw std::runtime_error("Input always has a value!"); }

  std::vector<Matrix> gradient(const Matrix &out_grad) override { throw std::runtime_error("叶子节点不会走反传"); }

  bool is_input() const override { return true; }
};

class ReLU final : public Operator {
 public:
  explicit ReLU(const OpPtr &v) : Operator({v}) {}

 private:
  Matrix compute() const override {
    const auto &x = inputs[0]->value();
    Matrix result(x);
    for (auto &v : result.data())
      if (v < 0)
        v = 0;
    return result;
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override { throw std::runtime_error("叶子节点不会走反传"); }
};

int main(int argc, char *argv[]) { std::cout << "Hello World!" << std::endl; }
