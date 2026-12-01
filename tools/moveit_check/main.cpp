// Collision queries against MoveIt's own engine (FCL), run offline inside a
// MoveIt Pro image. Used to confirm what the Python checks claim.
//
//   moveit_check check  <urdf> <srdf> <states>     contacts per named state
//   moveit_check sample <urdf> <srdf> <count>      contact counts per link pair
//
// A <states> file holds one "JOINTS name..." line followed by
// "STATE <label> value..." lines. Output is JSON on stdout.
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <moveit/collision_detection/collision_matrix.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/robot_model/robot_model.hpp>
#include <srdfdom/model.h>
#include <urdf_parser/urdf_parser.h>

namespace cd = collision_detection;

constexpr double kPadding = 0.01;  // MoveIt Pro's default link padding [m]

static std::string slurp(const std::string& path)
{
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot read " + path);
  std::stringstream out;
  out << in.rdbuf();
  return out.str();
}

static cd::CollisionResult selfCollisions(const cd::CollisionEnvConstPtr& env, const moveit::core::RobotState& state,
                                          const cd::AllowedCollisionMatrix& acm)
{
  cd::CollisionRequest request;
  request.contacts = true;
  request.max_contacts = 100000;
  request.max_contacts_per_pair = 1;
  cd::CollisionResult result;
  env->checkSelfCollision(request, result, state, acm);
  return result;
}

static void printPairs(const cd::CollisionResult& result)
{
  std::cout << "[";
  bool first = true;
  for (const auto& [names, contacts] : result.contacts)
  {
    std::cout << (first ? "" : ",") << "[\"" << names.first << "\",\"" << names.second << "\","
              << contacts.front().depth << "]";
    first = false;
  }
  std::cout << "]";
}

int main(int argc, char** argv)
{
  if (argc != 5)
  {
    std::cerr << "usage: moveit_check check|sample <urdf> <srdf> <states|count>\n";
    return 2;
  }
  const std::string mode = argv[1];
  const auto urdf = urdf::parseURDF(slurp(argv[2]));
  auto srdf = std::make_shared<srdf::Model>();
  if (!urdf || !srdf->initString(*urdf, slurp(argv[3])))
  {
    std::cerr << "could not parse the URDF or SRDF\n";
    return 1;
  }
  auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
  planning_scene::PlanningScene unpadded(model);
  planning_scene::PlanningScene padded(model);
  padded.getCollisionEnvNonConst()->setPadding(kPadding);

  size_t with_geometry = model->getLinkModelNamesWithCollisionGeometry().size();
  moveit::core::RobotState state(model);
  state.setToDefaultValues();

  if (mode == "check")
  {
    std::ifstream in(argv[4]);
    std::vector<std::string> joints;
    std::string line;
    std::cout << "{\"links_with_geometry\":" << with_geometry << ",\"states\":[";
    bool first = true;
    while (std::getline(in, line))
    {
      std::istringstream words(line);
      std::string tag;
      words >> tag;
      if (tag == "JOINTS")
      {
        for (std::string name; words >> name;)
          joints.push_back(name);
      }
      else if (tag == "STATE")
      {
        std::string label;
        words >> label;
        for (const auto& name : joints)
        {
          double value = 0.0;
          if (!(words >> value))
          {
            std::cerr << "state " << label << " has too few values\n";
            return 1;
          }
          state.setVariablePosition(name, value);
        }
        state.update();
        std::cout << (first ? "" : ",") << "{\"label\":\"" << label << "\",\"in_bounds\":"
                  << (state.satisfiesBounds() ? "true" : "false") << ",\"unpadded\":";
        printPairs(selfCollisions(unpadded.getCollisionEnvUnpadded(), state, unpadded.getAllowedCollisionMatrix()));
        std::cout << ",\"padded\":";
        printPairs(selfCollisions(padded.getCollisionEnv(), state, padded.getAllowedCollisionMatrix()));
        std::cout << "}";
        first = false;
      }
    }
    std::cout << "]}\n";
    return 0;
  }

  if (mode == "sample")
  {
    const long count = std::atol(argv[4]);
    const cd::AllowedCollisionMatrix everything;  // empty: every pair is checked
    std::map<std::pair<std::string, std::string>, std::pair<long, long>> hits;
    random_numbers::RandomNumberGenerator rng(1);
    for (long i = 0; i < count; ++i)
    {
      for (const auto* joint : model->getActiveJointModels())
      {
        std::vector<double> values(joint->getVariableCount());
        joint->getVariableRandomPositions(rng, values.data());
        state.setJointPositions(joint, values.data());
      }
      state.update();
      for (const auto& [names, c] : selfCollisions(unpadded.getCollisionEnvUnpadded(), state, everything).contacts)
        ++hits[names].first;
      for (const auto& [names, c] : selfCollisions(padded.getCollisionEnv(), state, everything).contacts)
        ++hits[names].second;
    }
    std::cout << "{\"samples\":" << count << ",\"pairs\":[";
    bool first = true;
    for (const auto& [names, n] : hits)
    {
      std::cout << (first ? "" : ",") << "[\"" << names.first << "\",\"" << names.second << "\"," << n.first << ","
                << n.second << "]";
      first = false;
    }
    std::cout << "]}\n";
    return 0;
  }

  std::cerr << "unknown mode " << mode << "\n";
  return 2;
}
