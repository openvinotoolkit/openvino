# How to build documentation

The following procedure was validated on Windows and Ubuntu operation systems.

## Table of content:

* [Installing dependencies](#installing-dependencies)
* [Building documentation](#building-documentation)

## Installing dependencies

The `doxygen` and `latex` must be installed in addition to usual build dependencies:

### Windows

* [miktex](https://miktex.org/)
* [doxygen](https://doxygen.nl/download.html) (version >= 1.8.20)
* [Graphviz](https://graphviz.org/download/)

### Ubuntu systems

* Latex and graphviz:

```sh
apt-get install texlive-full graphviz
```

* doxygen version >= 1.8.20:

```
$ git clone https://github.com/doxygen/doxygen.git
$ cd doxygen
$ git checkout Release_1_8_20
$ mkdir build
$ cd build
$ cmake ..
$ cmake --build . -j8
$ sudo make install
```

## Building documentation

You should run `cmake` with `-DENABLE_DOCS=ON` and it will find all dependencies automatically on Ubuntu systems, while on Windows we still need to specify paths to the installed dependencies:

```sh
cmake -DLATEX_COMPILER="C:/Program Files/MiKTeX/miktex/bin/x64/latex.exe" \
      -DDOXYGEN_DOT_EXECUTABLE="C:/Program Files (x86)/Graphviz2.38/bin/dot.exe" \
      -DDOXYGEN_EXECUTABLE="C:/Program Files/doxygen/bin/doxygen.exe" \
      -DENABLE_DOCS=ON \
      <path/to/openvino>
```

Once the dependencies are found, the project must be generated using CMake. The target `sphinx_docs` must be built to generate the documentation (including Doxygen API documentation when `-DENABLE_CPP_API=ON` is set); the generated files can be found at `<binary dir>/docs/_build/index.html`.

## See also

 * [OpenVINO README](../../README.md)
 * [OpenVINO Developer Documentation](index.md)
 * [How to Build OpenVINO](build.md)
