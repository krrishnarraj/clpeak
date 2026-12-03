#include <common/runtime_library.h>

#include <common/dynlib.h>

namespace xpupeak {

void RuntimeLibrary::choose(const std::string &file)
{
  requested_ = file;
  if (loaded_ || file == active_)
    return;
  active_ = file;
  attempted_ = false;
  error_.clear();
}

void RuntimeLibrary::retry()
{
  if (loaded_)
    return;
  attempted_ = false;
  error_.clear();
}

bool RuntimeLibrary::begin()
{
  if (attempted_)
    return false;
  attempted_ = true;
  named_ = absoluteModulePath(active_.c_str());
  return true;
}

void *RuntimeLibrary::openFile(const std::string &file, const char *what)
{
  void *lib = dynOpen({file.c_str()});
  if (!lib)
    error_ = std::string("could not load ") + what + " from '" + file + "'";
  return lib;
}

void *RuntimeLibrary::open(const char *what, const std::vector<std::string> &search,
                           const char *notFound)
{
  if (!active_.empty())
    return openFile(named_, what);
  for (const std::string &name : search)
    if (void *lib = dynOpen({name.c_str()}))
      return lib;
  error_ = notFound;
  return nullptr;
}

std::string RuntimeLibrary::pathOf(void *lib, void *anySymbol) const
{
  return active_.empty() ? dynPath(lib, anySymbol) : named_;
}

void RuntimeLibrary::adopt(const std::string &file)
{
  path_ = file;
  loaded_ = true;
}

bool RuntimeLibrary::pending() const
{
  if (!loaded_ || requested_ == active_)
    return false;
  return requested_.empty() || !sameModulePath(requested_, path_);
}

std::vector<std::string> macLibrarySearch(std::initializer_list<const char *> names)
{
  std::vector<std::string> out;
  for (const char *name : names)
    for (const char *dir : {"", "@executable_path/", "@loader_path/", "/opt/homebrew/lib/",
                            "/usr/local/lib/"})
      out.push_back(std::string(dir) + name);
  return out;
}

} // namespace xpupeak
