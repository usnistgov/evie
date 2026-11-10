"""Reference scripts for the two pipelines, runnable from the command line.

These are the Python counterparts of ``matlab/G2Image.m`` and
``matlab/EBC/mmdG2Image.m``: flat recipes that call the ``evie.*`` routines
directly and in order, so the pipeline can be read top to bottom and adapted
into your own routine.  They take their configuration from arguments and run
to completion without prompting.

The terminal UI and the dashboard run through ``evie.engine``; these scripts
deliberately bypass it, so that nothing sits between the reader and the
mathematics.

``evie.workflows`` holds the *interactive* front ends for the same two
pipelines, driven by the terminal UI.  The module names deliberately match:
the package path distinguishes the two front ends, and the shared names keep
the correspondence with the MATLAB scripts visible.

Both are exposed as console commands by ``pyproject.toml``::

    evie-g2image      --help
    evie-mmd-g2image  --help

and remain runnable from a checkout as ``python -m evie.cli.g2_image``.
Neither holds pipeline mathematics of its own; both orchestrate ``evie.*``.
"""
