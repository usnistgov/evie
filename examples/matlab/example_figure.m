function f = example_figure()
%EXAMPLE_FIGURE  A figure that can actually be printed headlessly.
%
%   ⚠ On Octave 10.3 you need BOTH halves of this, and neither alone works.
%
%   The global default is NOT sufficient. After graphics_toolkit('gnuplot'),
%   graphics_toolkit() correctly reports 'gnuplot', but a figure created as
%   figure('visible','off') still comes back with __graphics_toolkit__ =
%   'fltk', and printing it fails with
%
%       error: print: rendering with fltk toolkit requires visible figure
%              (DISPLAY='needs-to-be-defined')
%
%   The global default is also NECESSARY. With the default left at 'qt',
%   naming the toolkit on the figure is not enough either -- construction
%   itself fails with
%
%       error: __go_figure__: unable to create figure handle
%
%   So shared_setup sets the default and this helper names it on the figure.
%   On MATLAB the property does not exist and an invisible figure prints
%   without any of this.
%
%   ⚠ Setting the gnuplot default is not free: any graphics object updated in
%   a loop becomes very expensive under it. critEnsemble used to drive a
%   waitbar once per contour and cost 74 s instead of 2 s for that reason
%   (fixed -- it now skips the bar when no GUI is running). If an example ever
%   slows down by an order of magnitude for no visible reason, look for a
%   graphics handle being touched inside a loop.

    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        if any(strcmp(available_graphics_toolkits(), 'gnuplot'))
            f = figure('visible', 'off', '__graphics_toolkit__', 'gnuplot');
        else
            % No gnuplot: a VISIBLE fltk figure can still be printed, where an
            % invisible one cannot. Ugly on a desktop, but it works headless.
            f = figure();
        end
    else
        f = figure('visible', 'off');
    end
end
