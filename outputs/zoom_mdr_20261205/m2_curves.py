"""Training curves from the committed M2 update log, using only the standard library."""
import json
from itertools import groupby
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET


def write_curves(root, groups):
    with (root / 'steps.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream]
    steps = [row['step'] for row in rows]
    if not steps or steps != list(range(1, len(rows) + 1)):
        raise ValueError('Expected consecutive optimizer updates starting at 1')

    colors = ('#225e9c', '#a94818', '#117463', '#76478d')
    svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='900', height='785',
                     viewBox='0 0 900 785', attrib={'font-family': 'sans-serif', 'font-size': '12'})
    ET.SubElement(svg, 'title').text = 'M2 training metrics by optimizer update'
    ET.SubElement(svg, 'rect', width='900', height='785', fill='white')

    def label(parent, x, y, value, **attrs):
        ET.SubElement(parent, 'text', x=str(x), y=str(y), **attrs).text = value

    def x_coord(step):
        return 96 + 774 * (step - 1) / max(steps[-1] - 1, 1)

    metrics = ('loss', 'grad_norm', 'lr', 'tokens_per_second', 'group_loss')
    for index, metric in enumerate(metrics):
        panel = ET.SubElement(svg, 'g', id=metric)
        top = 32 + 150 * index
        title = {'group_loss': 'Per-group loss', 'tokens_per_second': 'Tokens/s'}.get(metric, metric)
        label(panel, 96, top - 10, title, **{'font-weight': 'bold'})
        if metric == 'group_loss':
            series = {g: [row[metric].get(g) for row in rows] for g in groups}
        else:
            series = {metric: [row[metric] for row in rows]}
        values = [v for data in series.values() for v in data if v is not None]
        low, high = min(values), max(values)
        if high == low:
            pad = abs(high) * .05 or 1.
            low, high = low - pad, high + pad
        for fraction in (0, .5, 1):
            y = top + 102 * fraction
            ET.SubElement(panel, 'line', x1='96', x2='870', y1=str(y), y2=str(y), stroke='#d5dce1')
            label(panel, 85, y + 4, f'{high - fraction * (high - low):.3g}', **{'text-anchor': 'end'})

        for j, (name, data) in enumerate(series.items()):
            color = colors[j % len(colors)]
            if metric == 'group_loss':
                label(panel, 310 + 130 * j, top - 10, name, fill=color)
            # A missing group has no observation at this update. Leave a gap.
            for present, run in groupby(zip(steps, data), key=lambda item: item[1] is not None):
                if present:
                    points = [(x_coord(s), top + 102 * (high - v) / (high - low)) for s, v in run]
                    if len(points) == 1:
                        x, y = points[0]
                        ET.SubElement(panel, 'circle', cx=f'{x:.2f}', cy=f'{y:.2f}', r='2', fill=color,
                                      attrib={'data-series': name})
                    else:
                        ET.SubElement(panel, 'polyline', points=' '.join(f'{x:.2f},{y:.2f}' for x, y in points),
                                      fill='none', stroke=color, attrib={'stroke-width': '1.6', 'data-series': name})
    ticks = sorted({1 + round((steps[-1] - 1) * i / 4) for i in range(5)})
    for step in ticks:
        label(svg, x_coord(step), 755, str(step), **{'text-anchor': 'middle'})
    label(svg, 483, 777, 'Optimizer update', **{'text-anchor': 'middle'})
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
        try:
            ET.ElementTree(svg).write(stream, encoding='utf-8', xml_declaration=True)
            stream.flush()
            os.replace(stream.name, root / 'curves.svg')
        finally:
            Path(stream.name).unlink(missing_ok=True)
