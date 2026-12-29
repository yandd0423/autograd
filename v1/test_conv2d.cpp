//
// Created by JasonYan on 2026/12/29.
//

#include <iostream>

#include "conv2d.h"
#include "matrix.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

dtype matrix_sum_product(const Matrix &a, const Matrix &b) {
  assert(a.rows() == b.rows() && a.cols() == b.cols());
  dtype acc = dtype{0};
  for (std::size_t r = 0; r < a.rows(); ++r) {
    for (std::size_t c = 0; c < a.cols(); ++c) {
      acc += a[r, c] * b[r, c];
    }
  }
  return acc;
}

double max_rel_err_with_location(const Matrix &analytic, const Matrix &numeric, std::size_t &worst_r,
                                 std::size_t &worst_c, double floor_denom = 1e-6) {
  assert(analytic.rows() == numeric.rows() && analytic.cols() == numeric.cols());
  double max_err = 0.0;
  worst_r = 0;
  worst_c = 0;

  for (std::size_t r = 0; r < analytic.rows(); ++r) {
    for (std::size_t c = 0; c < analytic.cols(); ++c) {
      const double a = static_cast<double>(analytic[r, c]);
      const double n = static_cast<double>(numeric[r, c]);
      const double denom = std::max(floor_denom, std::abs(a) + std::abs(n));
      const double err = std::abs(a - n) / denom;
      if (err > max_err) {
        max_err = err;
        worst_r = r;
        worst_c = c;
      }
    }
  }
  return max_err;
}

template <typename SetParamFn>
Matrix central_diff_grad(Conv2D &conv, const Matrix &base, const Matrix &out_grad, SetParamFn &&set_param,
                         dtype eps = dtype{1e-6}) {
  Matrix grad_num(base.rows(), base.cols(), dtype{0});

  for (std::size_t r = 0; r < base.rows(); ++r) {
    for (std::size_t c = 0; c < base.cols(); ++c) {
      Matrix plus = base;
      Matrix minus = base;
      plus[r, c] += eps;
      minus[r, c] -= eps;

      set_param(plus);
      const Matrix y_plus = conv.compute();

      set_param(minus);
      const Matrix y_minus = conv.compute();

      const dtype loss_plus = matrix_sum_product(y_plus, out_grad);
      const dtype loss_minus = matrix_sum_product(y_minus, out_grad);
      grad_num[r, c] = (loss_plus - loss_minus) / (dtype{2} * eps);

      if (r == 0 && c == 1) {
        std::cout << "[num-dbg] loss_plus=" << loss_plus << " loss_minus=" << loss_minus
                  << " diff=" << (loss_plus - loss_minus) << " grad_num=" << grad_num[r, c] << "\n";
      }
    }
  }

  // 恢复原始参数，避免污染后续检查或反向缓存
  set_param(base);
  (void)conv.compute();
  return grad_num;
}

void assert_grad_close(const std::string &tag, const Matrix &analytic, const Matrix &numeric, double threshold = 1e-6) {
  std::size_t wr = 0;
  std::size_t wc = 0;
  const double err = max_rel_err_with_location(analytic, numeric, wr, wc);
  if (!(err < threshold)) {
    std::cerr << "[FAIL] " << tag << " max_rel_err=" << err << " at (" << wr << ", " << wc << ")"
              << " analytic=" << analytic[wr, wc] << " numeric=" << numeric[wr, wc] << "\n";
    assert(false);
  }
  std::cout << "[PASS] " << tag << " max_rel_err=" << err << "\n";
}

constexpr dtype EPS = (sizeof(dtype) == sizeof(float)) ? dtype{1e-3} : dtype{1e-6};
constexpr double THRESHOLD = (sizeof(dtype) == sizeof(float)) ? 5e-3 : 1e-6;

void run_conv2d_gradcheck(const std::string &case_name, Matrix x, Matrix k, Matrix b, std::size_t stride_h,
                          std::size_t stride_w, std::size_t pad_h, std::size_t pad_w, bool has_bias = true,
                          dtype eps = EPS, double threshold = THRESHOLD) {
  auto x_op = std::make_shared<Input>(x);
  auto k_op = std::make_shared<Input>(k);
  auto b_op = std::make_shared<Input>(b);

  std::unique_ptr<Conv2D> conv;
  if (has_bias) {
    conv = std::make_unique<Conv2D>(x_op, k_op, b_op, stride_h, stride_w, pad_h, pad_w);
  } else {
    conv = std::make_unique<Conv2D>(x_op, k_op, stride_h, stride_w, pad_h, pad_w);
  }

  const Matrix y = conv->compute();

  // 构造非对称上游梯度，避免各位置对称掩盖行列/边界 bug
  Matrix out_grad(y.rows(), y.cols(), dtype{0});
  for (std::size_t r = 0; r < y.rows(); ++r) {
    for (std::size_t c = 0; c < y.cols(); ++c) {
      out_grad[r, c] = static_cast<dtype>((r + 1) * 0.7 - (c + 1) * 0.3 + 0.25);
    }
  }

  const auto grads = conv->gradient(out_grad);
  assert(grads.size() == (has_bias ? 3u : 2u));

  const Matrix num_dx = central_diff_grad(*conv, x, out_grad, [&](const Matrix &v) { x_op->set_value(v); }, eps);
  const Matrix num_dk = central_diff_grad(*conv, k, out_grad, [&](const Matrix &v) { k_op->set_value(v); }, eps);

  assert_grad_close(case_name + ".dx", grads[0], num_dx, threshold);
  assert_grad_close(case_name + ".dk", grads[1], num_dk, threshold);

  if (has_bias) {
    const Matrix num_db = central_diff_grad(*conv, b, out_grad, [&](const Matrix &v) { b_op->set_value(v); }, eps);
    assert_grad_close(case_name + ".db", grads[2], num_db, threshold);
  }
}

void test_conv2d_all_gradchecks() {
  Matrix x3(std::vector<dtype>{1, 2, 0, 3, 1, 4, 2, 0, 1}, 3, 3);
  Matrix k2(std::vector<dtype>{1, -1, 0, 2}, 2, 2);
  Matrix b(1, 1, 0.5);

  run_conv2d_gradcheck("s1_p0_bias", x3, k2, b, 1, 1, 0, 0, true);
  run_conv2d_gradcheck("s1_p1_bias", x3, k2, b, 1, 1, 1, 1, true);
  run_conv2d_gradcheck("s1_p0_no_bias", x3, k2, b, 1, 1, 0, 0, false);

  Matrix x5(5, 5, dtype{0});
  for (std::size_t r = 0; r < 5; ++r) {
    for (std::size_t c = 0; c < 5; ++c) {
      x5[r, c] = static_cast<dtype>((r * 3 + c * 2) % 7) * 0.4 - 1.1;
    }
  }
  Matrix k3(3, 3, dtype{0});
  for (std::size_t r = 0; r < 3; ++r) {
    for (std::size_t c = 0; c < 3; ++c) {
      k3[r, c] = static_cast<dtype>((r * 5 + c) % 5) * 0.3 - 0.6;
    }
  }
  run_conv2d_gradcheck("s2_p1_5x5_k3", x5, k3, b, 2, 2, 1, 1, true);
}

}  // namespace

void test_conv2d_with_your_matrix() {
  Matrix x(std::vector<dtype>{1, 2, 0, 3, 1, 4, 2, 0, 1}, 3, 3);
  Matrix k(std::vector<dtype>{1, -1, 0, 2}, 2, 2);
  Matrix b(1, 1, 0.5);
  Matrix out_grad(std::vector<dtype>{1, 2, 3, 4}, 2, 2);

  auto x_op = std::make_shared<Input>(x);
  auto k_op = std::make_shared<Input>(k);
  auto b_op = std::make_shared<Input>(b);

  Conv2D conv(x_op, k_op, b_op, 1, 1, 0, 0);
  const Matrix y = conv.compute();

  Matrix expected_y(std::vector<dtype>{1.5, 10.5, 2.5, -0.5}, 2, 2);
  assert(y == expected_y);

  const auto grads = conv.gradient(out_grad);
  assert(grads.size() == 3);

  Matrix expected_dx(std::vector<dtype>{1, 1, -2, 3, 3, 0, 0, 6, 8}, 3, 3);
  Matrix expected_dk(std::vector<dtype>{18, 21, 11, 13}, 2, 2);
  Matrix expected_db(1, 1, 10.0);

  std::cout << grads[0] << "\n" << expected_dx;
  assert(grads[0] == expected_dx);
  assert(grads[1] == expected_dk);
  assert(grads[2] == expected_db);
}

void test_conv2d_4x4_handcrafted() {
  Matrix x(std::vector<dtype>{1, 0, 2, 1, 3, 1, 0, 2, 0, 2, 1, 3, 1, 1, 2, 0}, 4, 4);
  Matrix k(std::vector<dtype>{2, -1, 1, 0}, 2, 2);
  Matrix b(1, 1, 1);
  Matrix out_grad(std::vector<dtype>{1, 0, 2, -1, 1, 0, 0, 2, -1}, 3, 3);

  auto x_op = std::make_shared<Input>(x);
  auto k_op = std::make_shared<Input>(k);
  auto b_op = std::make_shared<Input>(b);

  Conv2D conv(x_op, k_op, b_op, /*stride_h=*/1, /*stride_w=*/1, /*pad_h=*/0, /*pad_w=*/0);
  const Matrix y = conv.compute();

  Matrix expected_y(std::vector<dtype>{6, 0, 4, 6, 5, 0, 0, 5, 2}, 3, 3);
  assert(y == expected_y);

  const auto grads = conv.gradient(out_grad);
  assert(grads.size() == 3);

  Matrix expected_dx(std::vector<dtype>{2, -1, 4, -2, -1, 3, 1, 0, -1, 5, -4, 1, 0, 2, -1, 0}, 4, 4);
  Matrix expected_dk(std::vector<dtype>{6, 0, 5, 8}, 2, 2);
  Matrix expected_db(1, 1, 4);

  assert(grads[0] == expected_dx);
  assert(grads[1] == expected_dk);
  assert(grads[2] == expected_db);
}

int main(int argc, char *argv[]) {
  test_conv2d_with_your_matrix();
  test_conv2d_all_gradchecks();
  test_conv2d_4x4_handcrafted();
}
