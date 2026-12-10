"""Small mathematical plotting commands for VS Code notebooks and Colab.

Requires numpy, contourpy, sympy, plotly, and ipywidgets. Plot commands in a notebook
cell share axes and live sliders. Use ``with Plot(...)`` for explicit groups.
"""
import asyncio
import math
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, partial

import numpy as np
import plotly.graph_objects as go
import sympy as sp
from contourpy import contour_generator

__all__ = [
    'Slider', 'ParametricPlot', 'ImplicitPlot', 'ListPlot', 'Plot', 'Background',
    'sin', 'cos', 'exp', 'sqrt', 'pi', 'I', 'Sum', 'Re', 'Im',
    'symbols', 'Eq', 'x', 'y', 't', 'u',
    'yellow', 'red', 'cyan',
]

sin, cos, exp, sqrt = sp.sin, sp.cos, sp.exp, sp.sqrt
pi, symbols = sp.pi, sp.symbols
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

_BACKGROUND_COLORS = {
    'black': ('#000000', '#eeeeee', '#aaaaaa', '#202020'),
    'white': ('#ffffff', '#222222', '#777777', '#e5e5e5'),
}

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

_LIGHT_PANEL_CSS = """
<style>
.cell-output-ipywidget-background:has(.mathstudio-light),
.mathstudio-light,
.mathstudio-light .widget-output,
.mathstudio-light .output,
.mathstudio-light .output_area,
.mathstudio-light .output_subarea {
    background: #ffffff !important;
    color: #222222;
    margin: 0;
    padding: 0 !important;
    border: 0 !important;
}
.mathstudio-light {
    color-scheme: light;
}
.mathstudio-light .widget-label,
.mathstudio-light .widget-readout {
    color: #222222;
    background: transparent;
}
</style>
"""


def Background(color):
    """Set the current notebook cell's or Plot group's background to white or black."""
    Plot()._set_background(color)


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


@lru_cache(maxsize=256)
def _compile(arguments, expressions):
    # Reuse compiled formulas across layers and redraws.
    return sp.lambdify(arguments, expressions, 'numpy', docstring_limit=0)


def _array(value, shape):
    array = np.asarray(value, dtype=float)
    return np.broadcast_to(np.where(np.isfinite(array), array, np.nan), shape)


@dataclass
class _Layer:
    trace: dict
    evaluate: Callable
    parameters: tuple[str, ...]
    _static_data: dict | None = None

    def data(self, values):
        if self.parameters:
            # Use NumPy's NaN/inf handling even for slider-only subexpressions.
            return self.evaluate(*(np.float64(values[name]) for name in self.parameters))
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
    VS Code and Colab display live plots through the notebook's Plotly renderer.
    ``diagram.at(v=0.6)`` returns a static figure without changing the sliders.
    Use ``show=False`` to build a plot without displaying it.
    In a notebook cell, ``Plot(x=..., y=..., width=..., height=...)`` updates
    the shared figure. Only the supplied layout options are changed.
    Use ``background='white'`` or ``Background('white')`` to change the background.
    Set ``line_width`` and ``dash`` on ``Plot(expression, ...)`` to style its curve.
    In a ``with Plot(...)`` group, set these options on each plotting command.
    """

    def __new__(cls, *args, show=True, **kwargs):
        plot = (_active_plot.get() or _cell_plot) if show else None
        if type(plot) is cls:
            return plot
        return super().__new__(cls)

    def __init__(self, expression=None, *, x=None, y=None, width=None, height=None,
                 title=None, xlabel=None, ylabel=None, legend=None, background=None, show=True,
                 samples=2001, line_width=3, dash=None):
        shared = self is _active_plot.get() or self is _cell_plot
        if not shared:
            self._initialize(expression, show)
            if background is None:
                background = 'black'
            if expression is not None and x is None:
                x = (-6, 6)
        self._set_layout(x=x, y=y, width=width, height=height, title=title,
                         xlabel=xlabel, ylabel=ylabel, legend=legend, background=background)
        if expression is not None:
            variable = _DEFAULT_AXES[0]
            token = _active_plot.set(self)
            try:
                ParametricPlot(variable, expression, variable=variable,
                               interval=self.xrange or (-6, 6), samples=samples,
                               line_width=line_width, dash=dash)
            finally:
                _active_plot.reset(token)
        if not shared:
            shell = _notebook_shell() if show else None
            if shell is not None:
                _start_cell_plot(shell, self)
            elif expression is not None:
                self.display(show=show)

    def _initialize(self, expression, show):
        self.xrange, self.yrange = None, None
        self.layers, self.parameters = [], {}
        self.figure, self.result, self.sliders = None, None, {}
        self._replay = None
        self._displayed = False
        self._show = show
        self._tokens = []
        axis_theme = dict(
            automargin=True, linecolor='#506784', ticks='',
            title=dict(standoff=15), zerolinewidth=2,
        )
        self.layout = dict(
            title=None, width=750, height=550,
            template=dict(
                layout=dict(
                    autotypenumbers='strict', hovermode='closest',
                    hoverlabel=dict(align='left'), title=dict(x=0.05),
                    xaxis=axis_theme, yaxis=axis_theme,
                ),
                data=dict(scatter=[dict(marker=dict(line=dict(color='#283442')))]),
            ),
            showlegend=False,
            uirevision='mathstudio',
            xaxis=dict(title='x', zeroline=True, constrain='domain'),
            yaxis=dict(title='y', zeroline=True),
            margin=dict(l=55, r=25, t=25, b=50),
        )
        if expression is None:
            self.layout['yaxis'].update(scaleanchor='x', scaleratio=1)

    def _set_layout(self, *, x=None, y=None, width=None, height=None, title=None,
                    xlabel=None, ylabel=None, legend=None, background=None):
        ranges = {axis: _interval(bounds, axis) for axis, bounds in (('x', x), ('y', y))
                  if bounds is not None}
        if background is not None:
            self._set_background(background)
        for axis, bounds in ranges.items():
            setattr(self, f'{axis}range', bounds)
            self.layout[f'{axis}axis']['range'] = [float(value) for value in bounds]
        for axis, label in (('xaxis', xlabel), ('yaxis', ylabel)):
            if label is not None:
                self.layout[axis]['title'] = label
        self.layout.update({key: value for key, value in (
            ('width', width), ('height', height), ('title', title), ('showlegend', legend),
        ) if value is not None})
        if title is not None:
            self.layout['margin']['t'] = 60 if title else 25

    def _set_background(self, color):
        if not isinstance(color, str) or color not in _BACKGROUND_COLORS:
            raise ValueError("Background must be 'black' or 'white'")
        paper, foreground, zero, grid = _BACKGROUND_COLORS[color]
        self._background = color
        self.layout.update(paper_bgcolor=paper, plot_bgcolor=paper)
        self.layout.setdefault('font', {})['color'] = foreground
        for axis in ('xaxis', 'yaxis'):
            self.layout[axis].update(zerolinecolor=zero, gridcolor=grid)

    def __enter__(self):
        self._tokens.append(_active_plot.set(self))
        return self

    def __exit__(self, exc_type, exc, traceback):
        _active_plot.reset(self._tokens.pop())
        if exc_type is None and self is not _cell_plot and self is not _active_plot.get():
            self.display(show=self._show)

    def _add(self, layer):
        for name in layer.parameters:
            spec = _sliders.get()[name]
            if name in self.parameters and self.parameters[name] != spec:
                raise ValueError(f'Slider {name} was redefined within this plot')
            self.parameters[name] = spec
        self.layers.append(layer)

    def at(self, **values):
        """Evaluate a snapshot at given slider values (defaults to initial values)."""
        current = self._slider_values(values)
        drawing = self._drawing(current)
        return go.Figure(drawing._traces(current), drawing.layout)

    def _slider_values(self, values):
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
        if self._replay is not None and any(
                not current[name].is_integer() for name in self._replay[0]):
            raise ValueError('Loop sliders must have whole-number values')
        return current

    def _drawing(self, values):
        if self._replay is None:
            return self
        names, replay = self._replay
        return replay(tuple(values[name] for name in names))

    def _traces(self, values):
        return [layer.trace | layer.data(values) for layer in self.layers]

    def display(self, *, show=True):
        """Build the live display. Notebook widgets need a running Python kernel."""
        if self.result is None:
            if self.parameters:
                self.result = self._build_widgets()
            else:
                self.figure = self.result = self.at()
        if not show:
            return self.result
        if not self.parameters:
            self.figure.show()
            return self.result

        from IPython.display import display

        if self._in_colab:
            self.result = self._colab_panel()
            display(self.result)
            self._displayed = True
            return self.result
        display(self.result)
        self._displayed = True
        self._redraw()
        return self.result

    def _refresh_figure(self, values, changed):
        drawing = self._drawing(values)
        if drawing is not self._figure_drawing:
            self.figure = go.Figure(drawing._traces(values), drawing.layout)
            self._figure_drawing = drawing
            return
        with self.figure.batch_update():
            for trace, layer in zip(self.figure.data, drawing.layers):
                if not changed.isdisjoint(layer.parameters):
                    data = layer.data(values)
                    trace.x, trace.y = data['x'], data['y']

    def _build_widgets(self):
        import ipywidgets as widgets
        from IPython import get_ipython

        self._in_colab = type(get_ipython()).__module__.startswith('google.colab.')
        values = {name: spec.initial for name, spec in self.parameters.items()}
        drawing = self._drawing(values)
        self.figure = go.Figure(drawing._traces(values), drawing.layout)
        self._figure_drawing = drawing
        self._setting_colab_sliders = False
        self.output = widgets.Output(layout=widgets.Layout(
            margin='0', padding='0', border='0', width='100%',
        ))

        pending = None
        changed_sliders = set()
        next_update = 0
        update_interval = 0.075

        def apply_updates():
            nonlocal pending, next_update
            pending = None
            changed = changed_sliders.copy()
            changed_sliders.clear()
            values = {name: control.value for name, control in self.sliders.items()}
            self._refresh_figure(values, changed)
            if self._displayed and not self._in_colab:
                self._redraw()
            next_update = time.monotonic() + update_interval

        def queue_update(name, _change):
            nonlocal pending
            if self._setting_colab_sliders:
                return
            changed_sliders.add(name)
            if pending is not None:
                return
            if self._displayed and not self._in_colab:
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    pass
                else:
                    # Batch events before evaluating layers so a fast drag cannot queue old frames.
                    delay = max(0, next_update - time.monotonic())
                    pending = loop.call_later(delay, apply_updates)
                    return
            apply_updates()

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
            control.observe(partial(queue_update, name), names='value')
            self.sliders[name] = control

        children = [*self.sliders.values(), self.output]
        light = self._background == 'white'
        # Colab can leave the entire VBox blank when it contains this CSS widget.
        if not self._in_colab:
            stylesheet = widgets.HTML(value=_LIGHT_PANEL_CSS if light else _DARK_PANEL_CSS,
                                      layout=widgets.Layout(display='none'))
            children.insert(0, stylesheet)
        panel = widgets.VBox(
            children,
            layout=widgets.Layout(margin='0', padding='0', border='0',
                                  width='100%', overflow='auto'),
        )
        panel.add_class('mathstudio-light' if light else 'mathstudio-dark')
        return panel

    def _redraw(self):
        from IPython.utils.capture import capture_output

        # Timer callbacks may have no notebook message for Output to capture.
        # Publish the renderer's MIME data directly through the widget instead.
        with capture_output(stdout=False, stderr=False) as frame:
            self.figure.show()
        self.output.outputs = tuple(
            dict(output_type='display_data', data=output.data, metadata=output.metadata)
            for output in frame.outputs
        )

    def _colab_panel(self):
        from decimal import Decimal, ROUND_CEILING
        from html import escape
        import json
        from uuid import uuid4

        from google.colab import output
        from IPython.display import HTML, JSON
        from plotly.utils import PlotlyJSONEncoder

        callback = f'mathstudio.update_{uuid4().hex}'
        values = {name: slider.value for name, slider in self.sliders.items()}
        controls = []
        for name, spec in self.parameters.items():
            low, high, step = map(lambda value: Decimal(str(value)),
                                  (spec.minimum, spec.maximum, spec.step))
            ticks = ((high - low) / step).to_integral_value(rounding=ROUND_CEILING)
            # HTML range inputs can otherwise round an off-step maximum down.
            slider_max = low + ticks * step
            label = escape(name)
            value = values[name]
            controls.append(
                f'<label style="display:flex;align-items:center;gap:0.75rem">'
                f'<span style="min-width:70px">{label}</span>'
                f'<input aria-label="{label}" aria-valuemax="{high}" type="range" name="{label}" '
                f'min="{low}" max="{slider_max}" step="{step}" data-max="{high}" '
                f'value="{value}" data-value="{value}" style="flex:1">'
                f'<output style="min-width:4em">{value:g}</output></label>'
            )

        def update(requested, previous):
            current = self._slider_values(requested)
            previous = self._slider_values(previous)
            changed = {name for name in current if current[name] != previous[name]}
            changed_in_kernel = {name for name, slider in self.sliders.items()
                                 if current[name] != slider.value}
            if changed_in_kernel:
                self._refresh_figure(current, changed_in_kernel)
                self._setting_colab_sliders = True
                try:
                    for name in changed_in_kernel:
                        self.sliders[name].value = current[name]
                finally:
                    self._setting_colab_sliders = False
            if self._replay is not None and changed.intersection(self._replay[0]):
                # A loop slider can change the number and type of traces.
                return JSON({'figure': json.loads(self.figure.to_json())})

            drawing = self._drawing(current)
            indices = [index for index, layer in enumerate(drawing.layers)
                       if not changed.isdisjoint(layer.parameters)]
            patch = {
                'indices': indices,
                'x': [self.figure.data[index].x for index in indices],
                'y': [self.figure.data[index].y for index in indices],
            }
            return JSON(json.loads(json.dumps(patch, cls=PlotlyJSONEncoder)))

        output.register_callback(callback, update)
        script = """
        (() => {
            const chart = document.getElementById('{plot_id}');
            const panel = chart.closest('.mathstudio-colab');
            const sliders = [...panel.querySelectorAll('input[type="range"]')];
            const status = panel.querySelector('[role="status"]');
            const read = () => Object.fromEntries(
                sliders.map(slider => [slider.name, Number(slider.dataset.value)]));
            let applied = read();
            let updating = false;
            let pending = false;

            async function update() {
                pending = true;
                if (updating) return;
                updating = true;
                try {
                    while (pending) {
                        pending = false;
                        const values = read();
                        if (sliders.every(slider => values[slider.name] === applied[slider.name])) {
                            continue;
                        }
                        const reply = await google.colab.kernel.invokeFunction(
                            '__CALLBACK__', [values, applied], {});
                        const result = reply.data['application/json'];
                        if (result.figure) {
                            await Plotly.react(chart, result.figure.data, result.figure.layout);
                        } else if (result.indices.length) {
                            await Plotly.restyle(chart, {x: result.x, y: result.y}, result.indices);
                        }
                        applied = values;
                        status.textContent = '';
                    }
                } catch (error) {
                    status.textContent = 'Could not update the plot. ' + error.message;
                } finally {
                    updating = false;
                }
            }

            for (const slider of sliders) {
                slider.setAttribute('aria-valuetext', slider.dataset.value);
                slider.addEventListener('input', () => {
                    const value = Math.min(slider.valueAsNumber, Number(slider.dataset.max));
                    slider.dataset.value = value;
                    slider.setAttribute('aria-valuetext', value);
                    slider.nextElementSibling.value = Number(value.toPrecision(8));
                    update();
                });
            }
        })();
        """.replace('__CALLBACK__', callback)
        graph = self.figure.to_html(full_html=False, include_plotlyjs='cdn',
                                    post_script=script)
        panel_style = 'overflow:auto'
        if self._background == 'white':
            panel_style += ';color-scheme:light;background:#ffffff;color:#222222'
        return HTML(
            f'<div class="mathstudio-colab" style="{panel_style}">'
            f'{"".join(controls)}<div role="status"></div>{graph}</div>'
        )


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
        plot = Plot(show=False)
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
        if result is not None and result.success and plot.layers:
            plot.display()

    shell.events.register('post_run_cell', finish)


def _submit(layer, *, show=True, **plot_options):
    plot = _active_plot.get()
    if plot is not None:
        plot._add(layer)
        return layer
    plot = _cell_plot if show and _cell_plot is not None else Plot(show=show, **plot_options)
    plot._add(layer)
    if plot is _cell_plot:
        return None
    return plot.display(show=show)


def ParametricPlot(x=None, y=None, /, *, interval=None, variable=None, samples=None,
                   title=None, color='#2563eb', width=None, height=None, xlabel=None, ylabel=None,
                   line_width=3, dash=None, name=None, show=True, **ranges):
    """Plot (x, y) formulas, with sliders for their registered parameters.

    ``interval=(start, end)`` can contain sliders, e.g. ``interval=(0, length)``.
    Nonfinite slider-dependent bounds hide the curve until the bounds are finite.
    A named range such as ``r=(start, end)`` also selects the curve parameter.
    Include a third item for the sample count, as in ``r=(0, 2*pi, 400)``.
    If omitted, ``variable`` is inferred from the sole non-slider symbol in
    the coordinates, or defaults to u if there are none.
    Pass ``variable=...`` explicitly when the coordinates are ambiguous.
    Notebook cells share one plot's layout. Use ``show=False`` to return
    a standalone figure or slider VBox, or ``with Plot(...)`` for explicit groups.
    Call ``ParametricPlot(width=500, height=400)`` to resize the shared plot.
    If ``samples`` is omitted, coordinates linear in the parameter use two
    endpoints. Other formulas use 600 points.
    """
    layout = {key: value for key, value in (
        ('title', title), ('width', width), ('height', height), ('xlabel', xlabel), ('ylabel', ylabel),
    ) if value is not None}
    if x is None and y is None:
        plot = _active_plot.get() or _cell_plot
        if plot is None or not layout or ranges or interval is not None or variable is not None:
            raise ValueError('Provide two coordinates or layout options for the current plot')
        plot._set_layout(**layout)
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
        variable = matching.pop() if matching else sp.Symbol(parameter, real=True)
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
    if samples is None:
        linear = all(expr.is_polynomial(variable) and not expr.diff(variable).has(variable)
                     for expr in (x, y))
        samples = 2 if linear else 600
    if not isinstance(samples, int) or not 2 <= samples <= 10000:
        raise ValueError('samples must be an integer between 2 and 10000')
    params = _parameters((coordinate_symbols | bound_symbols) - {variable})
    coords = _compile((variable, *params), (x, y))

    def sample(low, high):
        return np.array([low, high]) if samples == 2 else np.linspace(low, high, samples)

    if bound_symbols:
        ends = _compile(params, bounds)
    else:
        fixed_grid = sample(*map(float, bounds))

    def evaluate(*args):
        if bound_symbols:
            with np.errstate(all='ignore'):
                low, high = map(float, ends(*args))
            if not all(map(math.isfinite, (low, high))):
                return dict(x=[], y=[])
            if low > high:
                raise ValueError('The parameter interval must be nondecreasing')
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
    return _submit(_Layer(trace, evaluate, tuple(map(str, params))), show=show, **layout)


def ImplicitPlot(expression, *, x=None, y=None, variables=None, samples=220,
                 color='darkslategray', line_width=1, dash=None, name=None, show=True):
    """Plot expression = 0, or Eq(left, right), on a rectangular grid.

    Use ** for powers and Eq(a, b) for an equation; Python's == tests equality.
    x and y specify intervals, defaulting to the enclosing Plot ranges.
    Bounds may use registered sliders, e.g. ``y=(height - 0.1, height + 0.1)``.
    A slider interval with equal bounds temporarily hides the contour.
    Axis symbols are inferred from the expression's free symbols, excluding sliders.
    A symbol named x goes on the horizontal axis and y on the vertical axis.
    Other symbols are ordered by name. Pass ``variables=(horizontal, vertical)``
    to specify the axes explicitly.
    Use ``line_width`` and ``dash`` to style the contour.
    """
    expression = sp.sympify(expression)
    if expression is sp.true or expression is sp.false:
        raise ValueError('Use Eq(left, right) or left - right, rather than ==')
    if isinstance(expression, sp.Equality):
        expression = expression.lhs - expression.rhs
    if variables is None:
        candidates = {symbol for symbol in expression.free_symbols
                      if str(symbol) not in _sliders.get()}
        if len(candidates) > 2:
            names = ', '.join(sorted(map(str, candidates)))
            raise ValueError(f'Cannot infer the plot axes from {names}. Pass variables= explicitly.')
        if len(candidates) == 2:
            vx, vy = sorted(
                candidates, key=lambda symbol: (str(symbol) != 'x', str(symbol) == 'y', str(symbol)),
            )
        else:
            vx, vy = _DEFAULT_AXES
            if candidates:
                symbol, = candidates
                if str(symbol) == 'y':
                    vy = symbol
                else:
                    vx = symbol
    else:
        vx, vy = variables
    plot = _active_plot.get()
    if plot is None and show:
        plot = _cell_plot
    if plot is not None:
        x = plot.xrange if x is None else x
        y = plot.yrange if y is None else y
    xb = _interval((-6, 6) if x is None else x, 'x', symbolic=True)
    yb = _interval((-6, 6) if y is None else y, 'y', symbolic=True)
    if not isinstance(samples, int) or not 20 <= samples <= 1000:
        raise ValueError('samples must be an integer between 20 and 1000')
    axes = {vx, vy}
    bound_symbols = set().union(*(bound.free_symbols for bound in (*xb, *yb)))
    if bound_symbols & axes:
        raise ValueError('Contour bounds cannot depend on the plot variables')
    params = _parameters((expression.free_symbols - axes) | bound_symbols)
    fun = _compile((vx, vy, *params), expression)

    def make_grid(x_low, x_high, y_low, y_high):
        gx = np.linspace(x_low, x_high, samples)
        gy = np.linspace(y_low, y_high, samples)
        return gx, gy

    if bound_symbols:
        bounds = _compile(params, (*xb, *yb))
    else:
        fixed_grid = make_grid(*map(float, (*xb, *yb)))

    def evaluate(*args):
        with np.errstate(all='ignore'):
            if bound_symbols:
                x_low, x_high, y_low, y_high = map(float, bounds(*args))
                if not (all(map(math.isfinite, (x_low, x_high, y_low, y_high)))
                        and x_low <= x_high and y_low <= y_high):
                    raise ValueError('Contour bounds must be finite and nondecreasing')
                if x_low == x_high or y_low == y_high:
                    return dict(x=[], y=[])
                gx, gy = make_grid(x_low, x_high, y_low, y_high)
            else:
                gx, gy = fixed_grid
            # Broadcast after evaluation so expressions in one axis stay one-dimensional.
            z = np.asarray(fun(gx[None, :], gy[:, None], *args), dtype=float)
            if z.shape != (samples, samples):
                z = np.broadcast_to(z, (samples, samples))
        generator = contour_generator(gx, gy, z, corner_mask=False, line_type='ChunkCombinedNan')
        points, = generator.lines(0)[0]

        # Isolated points keep the grid bounds in Plotly's autorange without drawing lines.
        extent = np.array([[gx[0], gy[0]], [np.nan, np.nan], [gx[-1], gy[-1]]])
        if points is not None:
            points = np.concatenate((points, [[np.nan, np.nan]], extent))
        else:
            points = extent
        return dict(x=points[:, 0], y=points[:, 1])

    trace = dict(type='scatter', mode='lines', connectgaps=False, hoverinfo='skip',
                 line=dict(color=color, width=line_width, dash=dash),
                 name=name, showlegend=name is not None)
    return _submit(_Layer(trace, evaluate, tuple(map(str, params))), show=show)


def ListPlot(x, y, *, color='cyan', points=10, lines=False, line_width=2, dash=None,
             text=None, text_size=16, name=None, show=True):
    """Plot coordinate lists, with optional text at the same live positions.

    Set ``points=0`` with ``text`` to draw labels without markers.
    Coordinates may include slider expressions and NaN gaps between lines.
    Set ``lines=True`` to connect the points with a line styled by ``line_width`` and ``dash``.
    """
    xs, ys = tuple(map(sp.sympify, x)), tuple(map(sp.sympify, y))
    if len(xs) != len(ys) or not xs:
        raise ValueError('ListPlot needs equally sized, nonempty coordinate lists')
    params = _parameters(set().union(*(v.free_symbols for v in (*xs, *ys))))
    fun = sp.lambdify(params, (xs, ys), 'numpy', cse=True, docstring_limit=0)
    shape = (len(xs),)

    def evaluate(*args):
        with np.errstate(all='ignore'):
            px, py = fun(*args)
        return dict(x=_array(px, shape), y=_array(py, shape))

    mode = 'lines+markers' if lines and points else 'lines' if lines else 'markers'
    if text is not None:
        mode = (mode + '+text') if lines or points else 'text'
    trace = dict(type='scatter', mode=mode, marker=dict(color=color, size=points),
                 line=dict(color=color, width=line_width, dash=dash),
                 text=text, textfont=dict(color=color, size=text_size),
                 name=name, showlegend=name is not None)
    return _submit(_Layer(trace, evaluate, tuple(map(str, params))), show=show)


_register_notebook_magic()
