//
// Created by JasonYan on 2026/12/19.
//

#include <iostream>
#include <memory>

#include "matrix.h"
#include "operator.h"
#include "test.h"

int main(int argc, char *argv[]) {
  // const auto A = std::make_shared<Input>(Matrix(std::vector<dtype>{1.0, -1.0, -2.0, 3.0}, 2));
  // const auto B = relu(A);
  // std::cout << "A:\n" << A->value() << std::endl;
  // std::cout << "B:\n" << B->value() << std::endl;
  //
  // Matrix x(std::vector<dtype>{1, 2, 3, 4, 5, 6}, 2, 3);
  // Matrix y(std::vector<dtype>{1, 2, 3, 4, 5, 6}, 3, 2);
  // std::cout << "x:\n" << x << std::endl;
  // std::cout << "y:\n" << y << std::endl;
  // std::cout << "x * y\n" << x * y << std::endl;
  // std::cout << "x.transpose()\n" << x.transpose() << std::endl;
  // assert(x.transpose().transpose() == x);
  // std::cout << "y.transpose()\n" << y.transpose() << std::endl;
  // assert(y.transpose().transpose() == y);
  //
  // {
  //   Matrix m(std::vector<dtype>({-0.3484, -1.3856, 0.7750, -2.4580, 0.8760, 0.3428, 0.2655, 0.3227, -0.0254, -0.5252,
  //                                -0.8504, -0.7489, -0.6334, 0.2397, 1.2442}),
  //            3, 5);
  //   const auto A = input(std::move(m));
  //   Targets targets({0, 1, 2});
  //   const auto B = cross_entropy_loss(A, targets);
  //   std::cout << "cross_entropy_loss\n" << B->value() << std::endl;
  //   assert(approx_equal(B->value(), 1.9983));
  // }
  //
  // check_matmul_relu_ce_grad();
  //
  // check_linear_relu_ce_grad();
  //
  // train_two_layer_mlp_test();

  test_max_pool2d();
}
