#include <algorithm>
#include <list>
#include <map>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <unordered_map>
namespace py = pybind11;
struct Order {
  long long id;
  int qty;
};
using Queue = std::list<Order>;
using Levels = std::map<int, Queue>;
struct Location {
  bool buy;
  int key;
  Queue::iterator pos;
};
using Trades = std::vector<std::tuple<long long, long long, int, int>>;
class Book {
  // Negative bid keys put both best prices at begin().
  Levels bids, asks;
  std::unordered_map<long long, Location> active;

public:
  bool cancel(long long id) {
    auto found = active.find(id);
    if (found == active.end())
      return false;
    auto [buy, key, pos] = found->second;
    auto &levels = buy ? bids : asks;
    auto level = levels.find(key);
    level->second.erase(pos);
    if (level->second.empty())
      levels.erase(level);
    active.erase(found);
    return true;
  }
  long long ahead(long long id) const {
    auto [buy, key, pos] = active.at(id);
    const auto &q = (buy ? bids : asks).at(key);
    long long volume = 0;
    for (auto it = q.begin(); it != pos; ++it)
      volume += it->qty;
    return volume;
  }
  std::vector<std::pair<int, long long>> depth(bool buy, int n) const {
    std::vector<std::pair<int, long long>> result;
    for (auto &[key, q] : buy ? bids : asks) {
      if (n <= 0)
        break;
      --n;
      long long total = 0;
      for (auto &order : q)
        total += order.qty;
      result.emplace_back(std::abs(key), total);
    }
    return result;
  }
  Trades submit(long long id, bool buy, int price, int qty,
                const std::string &kind) {
    if (active.count(id) || qty <= 0 || (kind != "market" && price <= 0) ||
        (kind != "limit" && kind != "market" && kind != "ioc" && kind != "fok"))
      throw std::invalid_argument("invalid order or duplicate live ID");
    auto &other = buy ? asks : bids;
    auto crosses = [&](int key) {
      return kind == "market" || key <= (buy ? price : -price);
    };
    if (kind == "fok") {
      int need = qty;
      for (auto &[key, q] : other) {
        if (!crosses(key))
          break;
        for (auto &o : q) {
          need -= o.qty;
          if (need <= 0)
            break;
        }
        if (need <= 0)
          break;
      }
      if (need > 0)
        return {};
    }
    Trades trades;
    while (qty && !other.empty() && crosses(other.begin()->first)) {
      auto &[key, q] = *other.begin();
      auto &maker = q.front();
      int fill = std::min(qty, maker.qty);
      trades.emplace_back(maker.id, id, std::abs(key), fill);
      qty -= fill;
      maker.qty -= fill;
      if (!maker.qty) {
        active.erase(maker.id);
        q.pop_front();
      }
      if (q.empty())
        other.erase(other.begin());
    }
    if (qty && kind == "limit") {
      int key = buy ? -price : price;
      auto &q = (buy ? bids : asks)[key];
      q.push_back({id, qty});
      active.emplace(id, Location{buy, key, std::prev(q.end())});
    }
    return trades;
  }
};
PYBIND11_MODULE(native, m) {
  py::class_<Book>(m, "Book")
      .def(py::init<>())
      .def("submit", &Book::submit)
      .def("cancel", &Book::cancel)
      .def("ahead", &Book::ahead)
      .def("depth", &Book::depth);
}
