//
// Created by JasonYan on 2026/12/29.
//

#ifndef AUTOGRAD_CONV2D_H
#define AUTOGRAD_CONV2D_H

#include "operator.h"

#include <cassert>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

class Conv2D final : public Operator {
  std::size_t stride_h_;
  std::size_t stride_w_;
  std::size_t pad_h_;
  std::size_t pad_w_;
  bool has_bias_;

  std::size_t in_rows_ = 0;
  std::size_t in_cols_ = 0;
  Matrix padded_x_;

  static Matrix pad_zeros(const Matrix &x, std::size_t pad_h, std::size_t pad_w) {
    const std::size_t rows = x.rows();
    const std::size_t cols = x.cols();
    Matrix out(rows + 2 * pad_h, cols + 2 * pad_w, dtype{0});
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t c = 0; c < cols; ++c) {
        out[r + pad_h, c + pad_w] = x[r, c];
      }
    }
    return out;
  }

 public:
  // 无偏置：inputs = {x, kernel}
  Conv2D(const OpPtr &x, const OpPtr &kernel, std::size_t stride_h = 1, std::size_t stride_w = 1, std::size_t pad_h = 0,
         std::size_t pad_w = 0)
      : Operator({x, kernel}),
        stride_h_(stride_h),
        stride_w_(stride_w),
        pad_h_(pad_h),
        pad_w_(pad_w),
        has_bias_(false) {
    assert(stride_h_ > 0 && stride_w_ > 0);
  }

  // 有偏置：inputs = {x, kernel, bias}，其中 bias 为 1x1 Matrix
  Conv2D(const OpPtr &x, const OpPtr &kernel, const OpPtr &bias, std::size_t stride_h = 1, std::size_t stride_w = 1,
         std::size_t pad_h = 0, std::size_t pad_w = 0)
      : Operator({x, kernel, bias}),
        stride_h_(stride_h),
        stride_w_(stride_w),
        pad_h_(pad_h),
        pad_w_(pad_w),
        has_bias_(true) {
    assert(stride_h_ > 0 && stride_w_ > 0);
  }

  Matrix compute() override {
    const auto &x = inputs[0]->value();
    const auto &k = inputs[1]->value();

    in_rows_ = x.rows();
    in_cols_ = x.cols();
    const std::size_t kh = k.rows();
    const std::size_t kw = k.cols();
    assert(kh > 0 && kw > 0);

    padded_x_ = pad_zeros(x, pad_h_, pad_w_);
    const std::size_t pad_rows = padded_x_.rows();
    const std::size_t pad_cols = padded_x_.cols();
    assert(pad_rows >= kh && pad_cols >= kw);

    const std::size_t out_rows = (pad_rows - kh) / stride_h_ + 1;
    const std::size_t out_cols = (pad_cols - kw) / stride_w_ + 1;

    const dtype bias_val = has_bias_ ? inputs[2]->value()[0, 0] : dtype{0};
    if (has_bias_) {
      assert(inputs[2]->value().rows() == 1 && inputs[2]->value().cols() == 1);
    }

    Matrix out(out_rows, out_cols, bias_val);
    for (std::size_t i = 0; i < out_rows; ++i) {
      for (std::size_t j = 0; j < out_cols; ++j) {
        dtype acc = out[i, j];
        const std::size_t base_r = i * stride_h_;
        const std::size_t base_c = j * stride_w_;
        for (std::size_t r = 0; r < kh; ++r) {
          for (std::size_t c = 0; c < kw; ++c) {
            acc += padded_x_[base_r + r, base_c + c] * k[r, c];
          }
        }
        out[i, j] = acc;
      }
    }

    // cached_value_ = out;
    return out;
  }

  std::vector<Matrix> gradient(const Matrix &out_grad) override {
    const auto &k = inputs[1]->value();
    const std::size_t kh = k.rows();
    const std::size_t kw = k.cols();
    const std::size_t out_rows = out_grad.rows();
    const std::size_t out_cols = out_grad.cols();

    assert(padded_x_.rows() >= kh && padded_x_.cols() >= kw);
    assert((padded_x_.rows() - kh) / stride_h_ + 1 == out_rows);
    assert((padded_x_.cols() - kw) / stride_w_ + 1 == out_cols);

    Matrix dx_padded(padded_x_.rows(), padded_x_.cols(), dtype{0});
    Matrix dk(kh, kw, dtype{0});
    dtype db_sum = dtype{0};

    for (std::size_t i = 0; i < out_rows; ++i) {
      for (std::size_t j = 0; j < out_cols; ++j) {
        const dtype g = out_grad[i, j];
        db_sum += g;
        const std::size_t base_r = i * stride_h_;
        const std::size_t base_c = j * stride_w_;

        for (std::size_t r = 0; r < kh; ++r) {
          for (std::size_t c = 0; c < kw; ++c) {
            const std::size_t pr = base_r + r;
            const std::size_t pc = base_c + c;
            dx_padded[pr, pc] += g * k[r, c];
            dk[r, c] += padded_x_[pr, pc] * g;
          }
        }
      }
    }

    Matrix dx(in_rows_, in_cols_, dtype{0});
    for (std::size_t r = 0; r < in_rows_; ++r) {
      for (std::size_t c = 0; c < in_cols_; ++c) {
        dx[r, c] = dx_padded[r + pad_h_, c + pad_w_];
      }
    }

    if (!has_bias_) {
      return {dx, dk};
    }

    Matrix db(1, 1, db_sum);
    return {dx, dk, db};
  }
};

#endif  // AUTOGRAD_CONV2D_H
