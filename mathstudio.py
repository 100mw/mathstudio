"""Small mathematical plotting commands for VS Code notebooks and Colab.

Requires numpy, sympy, plotly, and ipywidgets. Plot commands in a notebook
cell share axes and live sliders. Use ``with Plot(...)`` for explicit groups.
"""
import math
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np
import sympy as sp
import plotly.graph_objects as go

__all__ = [
    'Slider', 'ParametricPlot', 'ImplicitPlot', 'ListPlot', 'Plot',
    'sin', 'sinc', 'cos', 'tan', 'asin', 'acos', 'atan', 'exp', 'log', 'sqrt',
    'Abs', 'pi', 'E', 'I', 'Sum', 'Re', 'Im', 'When', 'symbols', 'Eq', 'x', 'y', 't', 'u',
    'yellow', 'red', 'cyan',
]

sin, cos, tan = sp.sin, sp.cos, sp.tan
sinc = sp.sinc  # sin(x) / x with the continuous value 1 at x = 0.
asin, acos, atan = sp.asin, sp.acos, sp.atan
exp, log, sqrt, Abs = sp.exp, sp.log, sp.sqrt, sp.Abs
pi, E, symbols = sp.pi, sp.E, sp.symbols
I, Re, Im = sp.I, sp.re, sp.im
yellow, red, cyan = 'yellow', 'red', 'cyan'
Eq = sp.Eq
x, y, t, u = sp.symbols('x y t u', real=True)
_DEFAULT_AXES = x, y


def Sum(expression, index, start, end):
    """Build a sum over the given index from start through end, inclusive.

    Call ``.doit()`` to explicitly evaluate a sum.
    """
    return sp.Sum(expression, (index, start, end))


def When(condition, value, otherwise=sp.nan):
    """Choose a value using a condition that can depend on sliders.

    By default the other value is NaN, which leaves a gap in a plot.
    Pass ``otherwise=0`` to omit a term from a sum.
    """
    return sp.Piecewise((value, condition), (otherwise, True))


@dataclass(frozen=True)
class _SliderSpec:
    minimum: float
    maximum: float
    step: float
    initial: float

    @property
    def whole_numbers(self):
        return all(value.is_integer() for value in (
            self.minimum, self.maximum, self.step, self.initial,
        ))

_sliders = ContextVar('mathstudio_sliders', default={})
_active_plot = ContextVar('mathstudio_plot', default=None)
_live_cell = ContextVar('mathstudio_live_cell', default=None)
_cell_plot = None

_DARK_PANEL_CSS = """
<style>
/* VS Code forces a white background on the widget's outer output wrapper. */
.cell-output-ipywidget-background:has(.mathstudio-dark) {
    background: #000000 !important;
    padding: 0 !important;
    border: 0 !important;
}
.mathstudio-dark {
    color-scheme: dark;
    background: #000000;
    color: #eeeeee;
    box-sizing: border-box;
    border-radius: 0;
    --jp-layout-color0: #111111;
    --jp-layout-color1: #111111;
    --jp-layout-color2: #262626;
    --jp-layout-color3: #404040;
    --jp-ui-font-color1: #eeeeee;
    --jp-widgets-color: #eeeeee;
    --jp-widgets-label-color: #eeeeee;
    --jp-widgets-readout-color: #eeeeee;
    --jp-widgets-input-color: #eeeeee;
    --jp-widgets-input-background-color: #262626;
    --jp-widgets-slider-track-color: #404040;
    --jp-widgets-slider-handle-background-color: #60a5fa;
    --jp-widgets-slider-handle-border-color: #93c5fd;
}
.mathstudio-dark .widget-label,
.mathstudio-dark .widget-readout {
    color: #eeeeee;
    background: transparent;
}
.mathstudio-dark .noUi-target {
    background: #404040;
    border-color: #525252;
    box-shadow: none;
}
.mathstudio-dark .noUi-connect { background: #60a5fa; }
.mathstudio-dark .noUi-handle {
    background: #60a5fa;
    border-color: #93c5fd;
    box-shadow: none;
}
.mathstudio-dark .widget-output,
.mathstudio-dark .output,
.mathstudio-dark .output_area,
.mathstudio-dark .output_subarea {
    background: #000000;
    color: #eeeeee;
    margin: 0;
    padding: 0;
    border: 0;
    box-shadow: none;
}
</style>
"""


def Slider(name, minimum, maximum, step, value=None):
    """Register a slider and return a SymPy symbol for use in formulas."""
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError('Slider name must be a valid Python identifier')
    low, high, increment = map(float, (minimum, maximum, step))
    if not all(map(math.isfinite, (low, high, increment))):
        raise ValueError('Slider bounds and step must be finite')
    if high <= low or increment <= 0:
        raise ValueError('Slider requires minimum < maximum and step > 0')
    initial = low if value is None else float(value)
    if not math.isfinite(initial) or not low <= initial <= high:
        raise ValueError('Initial slider value must be within the bounds')
    spec = _SliderSpec(low, high, increment, initial)
    _sliders.get()[name] = spec
    live = _live_cell.get()
    if live is not None:
        plot, counts = live
        if name in plot.parameters and plot.parameters[name] != spec:
            raise ValueError(f'Slider {name} was redefined within this plot')
        plot.parameters[name] = spec
        if name in counts:
            if not spec.whole_numbers:
                raise ValueError(f'{name} needs whole-number bounds, step, and initial value')
            return int(initial if counts[name] is None else counts[name])
    return sp.Symbol(name, real=True)


def _interval(value, label, symbolic=False):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f'{label} must be a two-element interval')
    bounds = tuple(sp.sympify(v) for v in value)
    if any(v.free_symbols for v in bounds):
        if symbolic:
            return bounds
        raise ValueError(f'{label} bounds must be numeric')
    low, high = map(float, bounds)
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f'{label} must be finite and increasing')
    return bounds


def _parameters(free):
    params = tuple(sorted(free, key=str))
    missing = [str(symbol) for symbol in params if str(symbol) not in _sliders.get()]
    if missing:
        raise ValueError('Undeclared slider(s): ' + ', '.join(missing))
    return params


def _array(value, shape):
    array = np.asarray(value, dtype=float)
    return np.broadcast_to(np.where(np.isfinite(array), array, np.nan), shape)


@dataclass
class _Layer:
    trace: dict
    evaluate: Callable
    parameters: tuple[sp.Symbol, ...]
    _static_data: dict | None = None

    def data(self, values):
        if self.parameters:
            return self.evaluate(*(values[str(symbol)] for symbol in self.parameters))
        if self._static_data is None:
            self._static_data = self.evaluate()
        return self._static_data


class Plot:
    """Plot an expression in x or combine layers with shared sliders.

    Example::

        Plot(sin(x), x=(-pi, pi), y=(-1.1, 1.1))

        with Plot(x=(-1, 7), y=(-1, 7)) as diagram:
            ParametricPlot(u, u, interval=(0, 7))
            ImplicitPlot(x**2 - y**2 - 1)

    ``diagram.figure`` is the live figure; ``diagram.sliders`` holds controls.
    Plots use Plotly's SVG traces with live sliders and zoom/pan controls.
    ``diagram.at(v=0.6)`` returns a static figure without changing the sliders.
    Use ``show=False`` to build a plot without displaying it.
    """

    def __init__(self, expression=None, *, x=None, y=None, width=750, height=550,
                 title=None, xlabel='x', ylabel='y', legend=False, show=True,
                 samples=2001):
        if expression is not None and x is None:
            x = (-6, 6)
        self.xrange = None if x is None else _interval(x, 'x')
        self.yrange = None if y is None else _interval(y, 'y')
        self.layers, self.parameters = [], {}
        self.figure, self.result, self.sliders = None, None, {}
        self._replay = None
        self._displayed = False
        self._show = show
        axis_theme = dict(
            automargin=True, linecolor='#506784', ticks='',
            title=dict(standoff=15), zerolinewidth=2,
        )
        self.layout = dict(
            title=title, width=width, height=height,
            template=dict(
                layout=dict(
                    autotypenumbers='strict', hovermode='closest',
                    hoverlabel=dict(align='left'), title=dict(x=0.05),
                    xaxis=axis_theme, yaxis=axis_theme,
                ),
                data=dict(scatter=[dict(marker=dict(line=dict(color='#283442')))]),
            ),
            paper_bgcolor='#000000', plot_bgcolor='#000000',
            font=dict(color='#eeeeee'), showlegend=legend,
            uirevision='mathstudio',
            xaxis=dict(title=xlabel, zeroline=True, zerolinecolor='#aaaaaa',
                       gridcolor='#202020', constrain='domain'),
            yaxis=dict(title=ylabel, zeroline=True,
                       zerolinecolor='#aaaaaa', gridcolor='#202020'),
            margin=dict(l=55, r=25, t=60 if title else 25, b=50),
        )
        if self.xrange is not None:
            self.layout['xaxis']['range'] = [float(v) for v in self.xrange]
        if self.yrange is not None:
            self.layout['yaxis']['range'] = [float(v) for v in self.yrange]
        if expression is None:
            self.layout['yaxis'].update(scaleanchor='x', scaleratio=1)
        else:
            variable = _DEFAULT_AXES[0]
            token = _active_plot.set(self)
            try:
                ParametricPlot(variable, expression, variable=variable,
                               interval=self.xrange, samples=samples)
            finally:
                _active_plot.reset(token)
            shell = _notebook_shell() if show else None
            if shell is None:
                self.display(show=show)
            elif _cell_plot is None:
                _start_cell_plot(shell, self)
            else:
                _cell_plot._add(self.layers[0])
                self.display(show=False)

    def __enter__(self):
        self._token = _active_plot.set(self)
        return self

    def __exit__(self, exc_type, exc, traceback):
        _active_plot.reset(self._token)
        if exc_type is None:
            self.display(show=self._show)

    def _add(self, layer):
        for symbol in layer.parameters:
            name = str(symbol)
            spec = _sliders.get()[name]
            if name in self.parameters and self.parameters[name] != spec:
                raise ValueError(f'Slider {name} was redefined within this plot')
            self.parameters[name] = spec
        self.layers.append(layer)

    def at(self, **values):
        """Evaluate a snapshot at given slider values (defaults to initial values)."""
        unknown = values.keys() - self.parameters.keys()
        if unknown:
            raise ValueError('Unknown slider(s): ' + ', '.join(sorted(unknown)))
        current = {name: spec.initial for name, spec in self.parameters.items()}
        for name, value in values.items():
            value = float(value)
            spec = self.parameters[name]
            if not math.isfinite(value) or not spec.minimum <= value <= spec.maximum:
                raise ValueError(f'{name} must be between {spec.minimum} and {spec.maximum}')
            current[name] = value
        drawing = self
        if self._replay is not None:
            names, replay = self._replay
            counts = tuple(current[name] for name in names)
            if not all(value.is_integer() for value in counts):
                raise ValueError('Loop sliders must have whole-number values')
            drawing = replay(counts)
        return go.Figure(
            data=[layer.trace | layer.data(current) for layer in drawing.layers],
            layout=drawing.layout,
        )

    def display(self, *, show=True):
        """Build the live display. Notebook widgets need a running Python kernel."""
        if self.result is None:
            self.figure = self.at()
            self.result = self._build_widgets() if self.parameters else self.figure
        if not show:
            return self.result
        if not self.parameters:
            self.figure.show()
            return self.result

        from IPython.display import display

        if self._in_colab:
            from google.colab import output

            output.enable_custom_widget_manager()
        display(self.result)
        self._displayed = True
        self._redraw()
        return self.result

    def _build_widgets(self):
        import ipywidgets as widgets
        from IPython import get_ipython

        self._in_colab = type(get_ipython()).__module__.startswith('google.colab.')
        self.output = widgets.Output(layout=widgets.Layout(
            margin='0', padding='0', border='0', width='100%',
        ))
        if self._replay is None:
            updates = {name: [] for name in self.parameters}
            for trace, layer in zip(self.figure.data, self.layers):
                for symbol in layer.parameters:
                    updates[str(symbol)].append((trace, layer))

        def update(changed, _change):
            values = {name: control.value for name, control in self.sliders.items()}
            if self._replay is not None:
                self.figure = self.at(**values)
            else:
                changes = [(trace, layer.data(values)) for trace, layer in updates[changed]]
                with self.figure.batch_update():
                    for trace, data in changes:
                        trace.update(data)
            if self._displayed:
                self._redraw()

        loop_sliders = self._replay[0] if self._replay is not None else ()
        for name, spec in self.parameters.items():
            integer = name in loop_sliders
            slider_type = widgets.IntSlider if integer else widgets.FloatSlider
            number = int if integer else float
            readout = 'd' if integer else '.0f' if spec.whole_numbers else '.3g'
            control = slider_type(
                value=number(spec.initial), min=number(spec.minimum), max=number(spec.maximum),
                step=number(spec.step), description=name, continuous_update=True,
                readout_format=readout,
                style={'description_width': '70px'},
                layout=widgets.Layout(width='95%'),
            )
            control.observe(partial(update, name), names='value')
            self.sliders[name] = control

        children = [*self.sliders.values(), self.output]
        # Colab can leave the entire VBox blank when it contains this CSS widget.
        if not self._in_colab:
            stylesheet = widgets.HTML(value=_DARK_PANEL_CSS,
                                      layout=widgets.Layout(display='none'))
            children.insert(0, stylesheet)
        panel = widgets.VBox(
            children,
            layout=widgets.Layout(margin='0', padding='0', border='0',
                                  width='100%', overflow='auto'),
        )
        panel.add_class('mathstudio-dark')
        return panel

    def _redraw(self):
        from IPython.display import clear_output
        with self.output:
            clear_output(wait=True)
            self.figure.show()


def _notebook_shell():
    try:
        from IPython import get_ipython
    except ImportError:
        return None

    shell = get_ipython()
    kernel = getattr(shell, 'kernel', None)
    if kernel is None and not type(shell).__module__.startswith('google.colab.'):
        return None
    if callable(get_parent := getattr(kernel, 'get_parent', None)):
        parent = get_parent()
        message_type = parent.get('header', {}).get('msg_type')
        if (message_type and message_type != 'execute_request') or parent.get('content', {}).get('silent'):
            return None
    return shell


def _live_plot_cell(line, cell):
    """Run a plotting cell again when its named loop sliders change."""
    names = tuple(line.split())
    if not names or len(set(names)) != len(names) or not all(name.isidentifier() for name in names):
        raise ValueError('Use %%mathstudio followed by the names of the loop sliders')
    shell = _notebook_shell()
    code = compile(cell, '<mathstudio cell>', 'exec')
    namespace = shell.user_ns.copy()
    sliders = _sliders.get().copy()

    def draw(counts):
        plot = Plot()
        slider_token = _sliders.set(sliders.copy())
        plot_token = _active_plot.set(plot)
        live_token = _live_cell.set((plot, dict(zip(names, counts))))
        try:
            exec(code, namespace.copy())
        finally:
            _live_cell.reset(live_token)
            _active_plot.reset(plot_token)
            _sliders.reset(slider_token)
        return plot

    plot = draw((None,) * len(names))
    missing = set(names) - plot.parameters.keys()
    if missing:
        raise ValueError('Declare these loop sliders in the cell: ' + ', '.join(sorted(missing)))
    initial = tuple(plot.parameters[name].initial for name in names)

    @lru_cache(maxsize=4)
    def replay(counts):
        if counts == initial:
            return plot
        drawing = draw(counts)
        if drawing.parameters != plot.parameters:
            raise ValueError('Slider declarations must stay the same when loop values change')
        return drawing

    plot._replay = names, replay
    plot.display()


def _register_notebook_magic():
    shell = _notebook_shell()
    if shell is not None:
        shell.register_magic_function(_live_plot_cell, 'cell', 'mathstudio')


def _start_cell_plot(shell, plot):
    global _cell_plot
    _cell_plot = plot

    def finish(result):
        global _cell_plot
        shell.events.unregister('post_run_cell', finish)
        _cell_plot = None
        if result is not None and result.success:
            plot.display()

    shell.events.register('post_run_cell', finish)


def _submit(layer, *, show=True, **plot_options):
    plot = _active_plot.get()
    if plot is not None:
        plot._add(layer)
        return layer
    shell = _notebook_shell() if show else None
    if shell is not None:
        if _cell_plot is None:
            _start_cell_plot(shell, Plot(**plot_options))
        _cell_plot._add(layer)
        return None
    plot = Plot(**plot_options)
    plot._add(layer)
    return plot.display(show=show)


def ParametricPlot(x=None, y=None, /, *, interval=None, variable=None, samples=None,
                   title=None, color='#2563eb', width=None, height=None, xlabel=None, ylabel=None,
                   line_width=3, dash=None, name=None, show=True, **ranges):
    """Plot (x, y) formulas, with sliders for their registered parameters.

    ``interval=(start, end)`` can contain sliders, e.g. ``interval=(0, length)``.
    A named range such as ``r=[start, end]`` also selects the curve parameter.
    Include a third item for the sample count, as in ``r=[0, 2*pi, 400]``.
    If omitted, ``variable`` is inferred from the sole non-slider symbol in
    the coordinates, or defaults to u if there are none.
    Pass ``variable=...`` explicitly when the coordinates are ambiguous.
    Notebook cells share the first plot's layout. Use ``show=False`` to return
    a standalone figure or slider VBox, or ``with Plot(...)`` for explicit groups.
    Call ``ParametricPlot(width=500, height=400)`` to resize the shared plot.
    Use ``samples=2`` for straight lines; curved plots default to 600 points.
    """
    if x is None:
        x = ranges.pop('x', None)
    if y is None:
        y = ranges.pop('y', None)
    layout = {key: value for key, value in (
        ('title', title), ('width', width), ('height', height), ('xlabel', xlabel), ('ylabel', ylabel),
    ) if value is not None}
    if x is None and y is None:
        plot = _active_plot.get() or _cell_plot
        if plot is None or not layout or ranges or interval is not None or variable is not None:
            raise ValueError('Provide two coordinates or layout options for the current plot')
        for axis, label in (('xaxis', 'xlabel'), ('yaxis', 'ylabel')):
            if label in layout:
                plot.layout[axis]['title'] = layout.pop(label)
        plot.layout.update(layout)
        return None
    if x is None or y is None:
        raise ValueError('ParametricPlot needs two coordinates')
    x, y = sp.sympify(x), sp.sympify(y)
    coordinate_symbols = x.free_symbols | y.free_symbols
    if ranges:
        if len(ranges) != 1 or interval is not None or variable is not None:
            raise ValueError('Use one named curve range or the interval and variable arguments')
        parameter, range_values = next(iter(ranges.items()))
        if not isinstance(range_values, (tuple, list)) or len(range_values) not in (2, 3):
            raise ValueError('A named curve range needs a start, end, and optional sample count')
        matching = {symbol for symbol in coordinate_symbols if str(symbol) == parameter}
        if len(matching) > 1:
            raise ValueError(f'More than one curve symbol is named {parameter}')
        variable = next(iter(matching), sp.Symbol(parameter, real=True))
        interval = range_values[:2]
        if len(range_values) == 3:
            if samples is not None:
                raise ValueError('Specify the sample count only once')
            samples = range_values[2]
    if variable is None:
        candidates = {symbol for symbol in coordinate_symbols if str(symbol) not in _sliders.get()}
        if len(candidates) > 1:
            names = ', '.join(sorted(map(str, candidates)))
            raise ValueError(f'Cannot infer the curve variable from {names}. Pass variable= explicitly.')
        variable = next(iter(candidates), u)
    if not isinstance(variable, sp.Symbol):
        raise ValueError('variable must be a SymPy symbol')
    bounds = _interval((0, 2*pi) if interval is None else interval, 'interval', symbolic=True)
    bound_symbols = bounds[0].free_symbols | bounds[1].free_symbols
    if variable in bound_symbols:
        raise ValueError('Parameter bounds cannot depend on the curve variable')
    samples = 600 if samples is None else samples
    if not isinstance(samples, int) or not 2 <= samples <= 10000:
        raise ValueError('samples must be an integer between 2 and 10000')
    params = _parameters((coordinate_symbols | bound_symbols) - {variable})
    coords = sp.lambdify((variable, *params), (x, y), 'numpy', docstring_limit=0)

    def sample(low, high):
        return np.array([low, high]) if samples == 2 else np.linspace(low, high, samples)

    if bound_symbols:
        ends = sp.lambdify(params, bounds, 'numpy', docstring_limit=0)
    else:
        fixed_grid = sample(*map(float, bounds))

    def evaluate(*args):
        if bound_symbols:
            with np.errstate(all='ignore'):
                low, high = map(float, ends(*args))
            if ranges and not all(map(math.isfinite, (low, high))):
                return dict(x=np.full(samples, np.nan), y=np.full(samples, np.nan))
            # Slider-dependent bounds can coincide, as for a zero-length pencil.
            if not all(map(math.isfinite, (low, high))) or low > high:
                raise ValueError('The parameter interval must be finite and nondecreasing')
            grid = sample(low, high)
        else:
            grid = fixed_grid
        with np.errstate(all='ignore'):
            px, py = (
                np.broadcast_to(np.asarray(value, dtype=float), grid.shape)
                for value in coords(grid, *args)
            )
        valid = np.isfinite(px) & np.isfinite(py)
        return dict(x=np.where(valid, px, np.nan), y=np.where(valid, py, np.nan))

    trace = dict(type='scatter', mode='lines', name=name, showlegend=name is not None,
                 line=dict(color=color, width=line_width, dash=dash))
    return _submit(_Layer(trace, evaluate, params), show=show, **layout)


def ImplicitPlot(expression, *, x=None, y=None, variables=None, samples=220,
                 color='darkslategray', line_width=1, name=None, show=True):
    """Plot expression = 0, or Eq(left, right), on a rectangular grid.

    Use ** for powers and Eq(a, b) for an equation; Python's == tests equality.
    x and y specify numeric intervals, defaulting to the enclosing Plot ranges.
    """
    expression = sp.sympify(expression)
    if expression is sp.true or expression is sp.false:
        raise ValueError('Use Eq(left, right) or left - right, rather than ==')
    if isinstance(expression, sp.Equality):
        expression = expression.lhs - expression.rhs
    vx, vy = _DEFAULT_AXES if variables is None else variables
    plot = _active_plot.get()
    if plot is None and show:
        plot = _cell_plot
    if plot is not None:
        x = plot.xrange if x is None else x
        y = plot.yrange if y is None else y
    xb = _interval((-6, 6) if x is None else x, 'x')
    yb = _interval((-6, 6) if y is None else y, 'y')
    if not isinstance(samples, int) or not 20 <= samples <= 1000:
        raise ValueError('samples must be an integer between 20 and 1000')
    params = _parameters(expression.free_symbols - {vx, vy})
    fun = sp.lambdify((vx, vy, *params), expression, 'numpy', docstring_limit=0)
    gx, gy = np.linspace(*map(float, xb), samples), np.linspace(*map(float, yb), samples)
    xx, yy = np.meshgrid(gx, gy, copy=False)

    def evaluate(*args):
        with np.errstate(all='ignore'):
            z = _array(fun(xx, yy, *args), xx.shape)
        return dict(x=gx, y=gy, z=z)

    trace = dict(type='contour', contours=dict(start=0, end=0, size=1, coloring='none'),
                 autocontour=False, showscale=False, hoverinfo='skip',
                 line=dict(color=color, width=line_width),
                 name=name, showlegend=name is not None)
    return _submit(_Layer(trace, evaluate, params), show=show)


def ListPlot(x, y, *, color='cyan', points=10, lines=False, line_width=2, dash=None,
             text=None, text_size=16, name=None, show=True):
    """Plot coordinate lists, with optional text at the same live positions.

    Set ``points=0`` with ``text`` to draw labels without markers.
    Coordinates may include slider expressions and NaN gaps between lines.
    """
    xs, ys = tuple(map(sp.sympify, x)), tuple(map(sp.sympify, y))
    if len(xs) != len(ys) or not xs:
        raise ValueError('ListPlot needs equally sized, nonempty coordinate lists')
    params = _parameters(set().union(*(v.free_symbols for v in (*xs, *ys))))
    fun = sp.lambdify(params, (xs, ys), 'numpy', cse=True, docstring_limit=0)
    shape = (len(xs),)

    def evaluate(*args):
        px, py = fun(*args)
        return dict(x=_array(px, shape), y=_array(py, shape))

    mode = 'lines+markers' if lines and points else 'lines' if lines else 'markers'
    if text is not None:
        mode = (mode + '+text') if lines or points else 'text'
    trace = dict(type='scatter', mode=mode, marker=dict(color=color, size=points),
                 line=dict(color=color, width=line_width, dash=dash),
                 text=text, textfont=dict(color=color, size=text_size),
                 name=name, showlegend=name is not None)
    return _submit(_Layer(trace, evaluate, params), show=show)


_register_notebook_magic()
