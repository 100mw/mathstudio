"""Small mathematical plotting commands for VS Code notebooks and Colab.

Requires numpy, sympy, plotly, and ipywidgets. Combine commands
inside ``with Plot(...)`` to share axes and live sliders.
"""
import math
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

import numpy as np
import sympy as sp
import plotly.graph_objects as go

__all__ = [
    'Slider', 'ParametricPlot', 'ImplicitPlot', 'ListPlot', 'Plot',
    'sin', 'sinc', 'cos', 'tan', 'asin', 'acos', 'atan', 'exp', 'log', 'sqrt',
    'Abs', 'pi', 'E', 'symbols', 'Eq', 'x', 'y', 't', 'u'
]

sin, cos, tan = sp.sin, sp.cos, sp.tan
sinc = sp.sinc  # sin(x) / x with the continuous value 1 at x = 0.
asin, acos, atan = sp.asin, sp.acos, sp.atan
exp, log, sqrt, Abs = sp.exp, sp.log, sp.sqrt, sp.Abs
pi, E, symbols = sp.pi, sp.E, sp.symbols
Eq = sp.Eq
x, y, t, u = sp.symbols('x y t u', real=True)
_DEFAULT_AXES = x, y


@dataclass(frozen=True)
class _SliderSpec:
    minimum: float
    maximum: float
    step: float
    initial: float

_sliders = {}
_active_plot = ContextVar('mathstudio_plot', default=None)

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
    _sliders[name] = _SliderSpec(low, high, increment, initial)
    return sp.Symbol(name, real=True)


def _interval(value, label, symbolic=False):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f'{label} must be a two-element interval')
    bounds = tuple(sp.sympify(v) for v in value)
    if any(v.free_symbols for v in bounds):
        if symbolic:
            return bounds
        raise ValueError(f'{label} bounds must be numeric')
    numeric = tuple(float(v) for v in bounds)
    if not all(map(math.isfinite, numeric)) or numeric[0] >= numeric[1]:
        raise ValueError(f'{label} must be finite and increasing')
    return bounds


def _parameters(free):
    params = tuple(sorted(free, key=str))
    missing = [str(symbol) for symbol in params if str(symbol) not in _sliders]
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
        self._displayed = False
        self._show = show
        self._expression_plot = expression is not None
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
            with self:
                ParametricPlot(variable, expression, variable=variable,
                               interval=self.xrange, samples=samples)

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
            spec = _sliders[name]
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
        return go.Figure(
            data=[layer.trace | layer.data(current) for layer in self.layers],
            layout=self.layout,
        )

    def display(self, *, show=True):
        """Build the live display. Notebook widgets need a running Python kernel."""
        if self.result is None:
            self.figure = self.at()
            self.result = self._build_widgets() if self.parameters else self.figure
        if show:
            if self.parameters:
                from IPython.display import display
                display(self.result)
                if self.output is not None:
                    self._displayed = True
                    self._redraw()
            else:
                self.figure.show()
        return self.result

    def _build_widgets(self):
        import ipywidgets as widgets
        from IPython import get_ipython

        updates = {name: [] for name in self.parameters}
        for trace, layer in zip(self.figure.data, self.layers):
            for symbol in layer.parameters:
                updates[str(symbol)].append((trace, layer))

        def update(changed, _change):
            values = {name: control.value for name, control in self.sliders.items()}
            changes = [(trace, layer.data(values)) for trace, layer in updates[changed]]
            with self.figure.batch_update():
                for trace, data in changes:
                    trace.update(data)
            if self._displayed:
                self._redraw()

        for name, spec in self.parameters.items():
            whole_numbers = all(value.is_integer() for value in (
                spec.minimum, spec.maximum, spec.step, spec.initial,
            ))
            control = widgets.FloatSlider(
                value=spec.initial, min=spec.minimum, max=spec.maximum,
                step=spec.step, description=name, continuous_update=True,
                readout_format='.0f' if whole_numbers else '.3g',
                style={'description_width': '70px'},
                layout=widgets.Layout(width='95%'),
            )
            control.observe(partial(update, name), names='value')
            self.sliders[name] = control

        if self._expression_plot and type(get_ipython()).__module__.startswith('google.colab.'):
            self.output = None
            return self._build_colab_output()

        self.output = widgets.Output(layout=widgets.Layout(
            margin='0', padding='0', border='0', width='100%',
        ))
        stylesheet = widgets.HTML(value=_DARK_PANEL_CSS,
                                  layout=widgets.Layout(display='none'))
        panel = widgets.VBox(
            [stylesheet, *self.sliders.values(), self.output],
            layout=widgets.Layout(margin='0', padding='0', border='0',
                                  width='100%', overflow='auto'),
        )
        panel.add_class('mathstudio-dark')
        return panel

    def _build_colab_output(self):
        """Display the chart and controls directly in Colab's cell output."""
        from html import escape
        from json import loads
        from uuid import uuid4

        from google.colab import output
        from IPython.display import HTML, JSON
        from plotly.offline import get_plotlyjs_version

        panel_id = f'mathstudio-{uuid4().hex}'

        def update(values):
            for name, value in values.items():
                self.sliders[name].value = value
            return JSON(loads(self.figure.to_json()))

        output.register_callback(panel_id, update)
        controls = ''.join(
            f'<label style="display:flex;gap:.75em;align-items:center;padding:.25em">'
            f'{escape(name)}<input name="{escape(name)}" type="range" style="flex:1" '
            f'min="{control.min}" max="{control.max}" step="{control.step}" '
            f'value="{control.value}"><output>{control.value:g}</output></label>'
            for name, control in self.sliders.items()
        )
        figure_json = self.figure.to_json().replace('<', r'\u003c')
        plotly_url = f'https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js'
        return HTML(f"""
<div id="{panel_id}" style="background:#000;color:#eee;overflow:auto">
  {controls}
  <div role="status">Loading plot…</div>
  <div class="mathstudio-chart"></div>
</div>
<script>
(async () => {{
    const panel = document.getElementById("{panel_id}");
    const chart = panel.querySelector(".mathstudio-chart");
    const status = panel.querySelector("[role=status]");
    const controls = [...panel.querySelectorAll("input")];
    try {{
        const plotly = await new Promise((resolve, reject) => {{
            const script = document.createElement("script");
            script.src = "{plotly_url}";
            script.onload = () => resolve(window.Plotly);
            script.onerror = () => reject(new Error("Could not load Plotly."));
            document.head.appendChild(script);
        }});
        const initial = {figure_json};
        await plotly.newPlot(chart, initial.data, initial.layout);
        status.textContent = "";
        let pending = null;
        let updating = false;
        for (const control of controls) {{
            control.addEventListener("input", async () => {{
                control.nextElementSibling.value = control.value;
                pending = Object.fromEntries(controls.map(slider => [slider.name, slider.valueAsNumber]));
                if (updating) return;
                updating = true;
                try {{
                    while (pending) {{
                        const values = pending;
                        pending = null;
                        const reply = await google.colab.kernel.invokeFunction("{panel_id}", [values], {{}});
                        const figure = reply.data["application/json"];
                        await plotly.react(chart, figure.data, figure.layout);
                        status.textContent = "";
                    }}
                }} catch (error) {{
                    status.textContent = "Could not update the plot. Rerun the cell to reconnect.";
                }} finally {{
                    updating = false;
                }}
            }});
        }}
    }} catch (error) {{
        status.textContent = "Could not display the plot. " + error.message;
    }}
}})();
</script>""")

    def _redraw(self):
        from IPython.display import clear_output
        with self.output:
            clear_output(wait=True)
            self.figure.show()


def _submit(layer, *, show=True, **plot_options):
    plot = _active_plot.get()
    if plot is not None:
        plot._add(layer)
        return layer
    plot = Plot(**plot_options)
    plot._add(layer)
    return plot.display(show=show)


def ParametricPlot(x, y, *, interval=(0, 2 * pi), variable=u, samples=600,
                   title=None, color='#2563eb', width=750, height=550,
                   line_width=3, dash=None, name=None, show=True):
    """Plot (x, y) formulas, with sliders for their registered parameters.

    ``interval=(start, end)`` can contain sliders, e.g. ``interval=(0, length)``.
    ``variable`` defaults to the symbol u. Pass ``variable=t`` to use t.
    Outside a Plot block this returns a figure or slider VBox.
    Use ``samples=2`` for straight lines; curved plots default to 600 points.
    """
    x, y = sp.sympify(x), sp.sympify(y)
    if not isinstance(variable, sp.Symbol):
        raise ValueError('variable must be a SymPy symbol')
    bounds = _interval(interval, 'interval', symbolic=True)
    bound_symbols = bounds[0].free_symbols | bounds[1].free_symbols
    if variable in bound_symbols:
        raise ValueError('Parameter bounds cannot depend on the curve variable')
    if not isinstance(samples, int) or not 2 <= samples <= 10000:
        raise ValueError('samples must be an integer between 2 and 10000')
    params = _parameters((x.free_symbols | y.free_symbols | bound_symbols) - {variable})
    coords = sp.lambdify((variable, *params), (x, y), 'numpy', docstring_limit=0)

    def sample(low, high):
        return np.array([low, high]) if samples == 2 else np.linspace(low, high, samples)

    if bound_symbols:
        ends = sp.lambdify(params, bounds, 'numpy', docstring_limit=0)
    else:
        fixed_grid = sample(*map(float, bounds))

    def evaluate(*args):
        if bound_symbols:
            low, high = map(float, ends(*args))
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
    return _submit(_Layer(trace, evaluate, params), title=title, width=width, height=height, show=show)


def ImplicitPlot(expression, *, x=None, y=None, variables=None, samples=220,
                 color='darkslategray', line_width=1, name=None, show=True):
    """Plot expression = 0, or Eq(left, right), on a rectangular grid.

    Use ** for powers and Eq(a, b) for an equation; Python's == tests equality.
    x and y specify numeric intervals, defaulting to the enclosing Plot ranges.
    """
    if expression is True or expression is False or expression in (sp.true, sp.false):
        raise ValueError('Use Eq(left, right) or left - right, rather than ==')
    expression = sp.sympify(expression)
    if isinstance(expression, sp.Equality):
        expression = expression.lhs - expression.rhs
    vx, vy = _DEFAULT_AXES if variables is None else variables
    plot = _active_plot.get()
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
