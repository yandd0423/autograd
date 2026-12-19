//
// Created by JasonYan on 2026/12/20.
//

#ifndef AUTOGRAD_AUTOGRAD_H
#define AUTOGRAD_AUTOGRAD_H

#include <map>
#include <set>

#include "matrix.h"
#include "operator.h"

class AutoGrad {
  OpPtr out_;
  std::vector<OpPtr> rev_topo_order_;
  std::map<OpPtr, Matrix> out_grads_;

 public:
  explicit AutoGrad(const OpPtr &out) : out_(out) {
    assert(out_ != nullptr);
    rev_topo_sort(out);
  }

  Matrix forward() {
    invalidate_value();
    return out_->value();
  }

  void backward(const Matrix &out_grad = Matrix::Empty) {
    clear_grad();
    const auto &v = out_->value();
    if (out_grad.empty()) {
      out_grads_[out_] = Matrix::Ones(v.rows(), v.cols());
    } else {
      assert(out_grad.rows() == v.rows() && out_grad.cols() == v.cols());
      out_grads_[out_] = out_grad;
    }

    for (auto &node : rev_topo_order_) {
      node->set_grad(out_grads_[node]);
      if (node->is_input())
        continue;

      auto G = node->gradient(node->grad());
      assert(G.size() == node->Inputs().size());
      for (size_t i = 0; i < node->Inputs().size(); ++i) {
        auto input_node = node->Inputs()[i];
        if (out_grads_[input_node].empty())
          out_grads_[input_node] = G[i];
        else
          out_grads_[input_node] += G[i];
      }
    }
  }

 private:
  void dfs(const OpPtr &node, std::set<OpPtr> &visited) {
    if (!visited.contains(node)) {
      visited.insert(node);
      for (const auto &c : node->Inputs()) {
        dfs(c, visited);
      }
      rev_topo_order_.push_back(node);
    }
  }

  void rev_topo_sort(const OpPtr &out) {
    std::set<OpPtr> visited;
    dfs(out, visited);
    std::reverse(rev_topo_order_.begin(), rev_topo_order_.end());
  }

  void invalidate_value() {
    for (auto &node : rev_topo_order_)
      if (!node->is_input())
        node->invalidate_value();
  }

  void clear_grad() {
    for (auto &node : rev_topo_order_) {
      node->clear_grad();
      out_grads_[node].clear();
    }
  }
};

#endif  // AUTOGRAD_AUTOGRAD_H
