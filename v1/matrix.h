//
// Created by JasonYan on 2026/12/20.
//

#ifndef AUTOGRAD_MATRIX_H
#define AUTOGRAD_MATRIX_H

#include <cassert>
#include <cmath>
#include <ostream>
#include <random>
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

  explicit Matrix(const dtype e) : rows_{1}, cols_{1}, data_{e} {}

  Matrix(const std::size_t rows, const std::size_t cols, const dtype default_value = 0)
      : rows_{rows}, cols_{cols}, data_(rows_ * cols_, default_value) {}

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

  static Matrix Empty;

  static Matrix Ones(std::size_t rows, std::size_t cols) { return {std::vector<dtype>(rows * cols, 1), rows, cols}; }

  dtype operator[](const std::size_t row, const std::size_t col) const { return data_[row * cols_ + col]; }

  dtype &operator[](const std::size_t row, const std::size_t col) { return data_[row * cols_ + col]; }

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

  Matrix &operator*=(const dtype c) {
    for (auto &v : data_)
      v *= c;
    return *this;
  }

  Matrix operator*(const dtype c) const {
    Matrix result(*this);
    result *= c;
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

  operator dtype() const {
    assert(rows_ == 1 && cols_ == 1);
    return data_[0];
  }

  bool empty() const { return data_.empty(); }

  void clear() {
    for (auto &v : data_)
      v = 0;
  }
};

Matrix operator*(const dtype c, const Matrix &m) {
  Matrix result(m);
  result *= c;
  return result;
}

std::ostream &operator<<(std::ostream &os, const Matrix &m) {
  for (std::size_t row = 0; row < m.rows_; ++row) {
    for (std::size_t col = 0; col < m.cols_; ++col) {
      os << m.data_[row * m.cols_ + col] << " ";
    }
    os << std::endl;
  }
  return os;
}

Matrix Matrix::Empty = Matrix();

inline Matrix ones(const std::size_t rows, const std::size_t cols) {
  return {std::vector<dtype>(rows * cols, 1), rows, cols};
}

inline Matrix ones(const std::size_t n) { return {std::vector<dtype>(n * n, 1), n, n}; }

inline Matrix ones_like(const Matrix &m) { return {std::vector<dtype>(m.rows() * m.cols(), 1), m.rows(), m.cols()}; }

inline Matrix zeros(const std::size_t rows, const std::size_t cols) {
  return {std::vector<dtype>(rows * cols, 0), rows, cols};
}

inline Matrix zeros(const std::size_t n) { return {std::vector<dtype>(n * n, 0), n, n}; }

inline Matrix zeros_like(const Matrix &m) { return {std::vector<dtype>(m.rows() * m.cols(), 0), m.rows(), m.cols()}; }

inline Matrix kaiming_uniform(const std::size_t rows, const std::size_t cols) {
  std::mt19937 gen_(std::random_device{}());

  const auto fan_in = rows;
  // auto fan_out = shape[1];
  auto gain = std::sqrt(2.0f);
  auto bound = gain * std::sqrt(3.0f / static_cast<dtype>(fan_in));

  std::uniform_real_distribution<dtype> distr(-bound, bound);

  Matrix result(rows, cols);
  for (auto &v : result.data())
    v = distr(gen_);
  return result;
}

// _________________________________ init _________________________________ //

Matrix init_weights_he(std::size_t in_dim, std::size_t out_dim, unsigned int seed = 42) {
  std::mt19937 rng(seed);
  const dtype stddev = std::sqrt(2.0f / static_cast<dtype>(in_dim));
  std::normal_distribution<dtype> dist(0.0f, stddev);

  Matrix w(in_dim, out_dim);
  for (auto &v : w.data()) {
    v = dist(rng);
  }
  return w;
}

Matrix init_weights_xavier(std::size_t in_dim, std::size_t out_dim, unsigned int seed = 42) {
  std::mt19937 rng(seed);
  const dtype stddev = std::sqrt(2.0f / static_cast<dtype>(in_dim + out_dim));
  std::normal_distribution<dtype> dist(0.0f, stddev);

  Matrix w(in_dim, out_dim);
  for (auto &v : w.data()) {
    v = dist(rng);
  }
  return w;
}

Matrix init_bias_zeros(std::size_t out_dim) { return Matrix(1, out_dim); }

// _______________________________ init end _______________________________ //
#endif  // AUTOGRAD_MATRIX_H
