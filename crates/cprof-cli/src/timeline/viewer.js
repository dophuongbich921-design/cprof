'use strict';
const element = id => document.getElementById(id);
const {info: [meta, tracks, labels], events} = JSON.parse(element('trace').textContent);
element('trace').remove();
const palette = {
  kernel: ['Kernel', '#59d8b3'], comm: ['通信', '#b49afa'], memory: ['内存', '#72b9fd'],
  graph: ['Graph', '#fb91ca'], api: ['CUDA API', '#98a8fd'], sync: ['同步', '#efb465'],
  alloc: ['分配', '#98c8d0'], other: ['其他', '#b6bfcf'], trigger: ['触发', '#ff827b']
};
const category = event => labels[event[3]].category;
const color = event => palette[category(event)][1];
const endOf = event => event[0] + event[1];
const trigger = events.find(event => category(event) === 'trigger');
const duration = events.reduce((last, event) => Math.max(last, endOf(event)), 0);
const extent = Math.max(1, duration);
const chart = element('plot'), axis = element('axis'), mini = element('mini');
const scrollArea = element('scroll'), search = element('search');
const pid = element('pid'), device = element('device');
const disabled = new Set(), collapsed = new Set();
let groups = [], rows = [], filtered = [], selected = null;
let left = 0, span = extent, rowHeight, width, height, miniBars;
let pending = false, pointer = null, drag = null, statsDirty = true, autoCollapse = true;

function time(ns, digits = 3) {
  for (const [factor, suffix] of [[1e9,'s'],[1e6,'ms'],[1e3,'µs'],[1,'ns']]) {
    if (ns >= factor || factor === 1) return `${Number((ns / factor).toFixed(digits))} ${suffix}`;
  }
}

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function lowerBound(list, before) {
  let low = 0, high = list.length;
  while (low < high) {
    const mid = (low + high) >>> 1;
    if (before(list[mid])) low = mid + 1;
    else high = mid;
  }
  return low;
}

function schedule() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(draw);
}

function setRange(start, length) {
  span = Math.min(extent, Math.max(1, Math.round(length)));
  left = Math.max(0, Math.min(extent - span, Math.round(start)));
  statsDirty = true;
  schedule();
}

function zoom(factor, anchor = .5) {
  const length = Math.min(extent, Math.max(1, span * factor));
  setRange(left + (span - length) * anchor, length);
}

function focusEvent(event) {
  const length = Math.min(extent, Math.max(event[1] * 6, 100));
  setRange(event[0] + (event[1] - length) / 2, length);
}

function buildRows() {
  const container = element('rows');
  container.replaceChildren();
  rows = [];
  for (const group of groups) {
    const header = node('button', group.name, 'row group');
    header.append(node('small', `PID ${group.pid}`));
    header.setAttribute('aria-expanded', !collapsed.has(group.key));
    header.onclick = () => {
      if (!collapsed.delete(group.key)) collapsed.add(group.key);
      buildRows();
      rows.find(row => row.group === group).item.focus({preventScroll:true});
    };
    rows.push({item:header, group});
    container.append(header);
    if (collapsed.has(group.key)) continue;
    for (const lane of group.lanes) {
      const track = tracks[lane.id];
      const text = track.kind === 'cpu' ? `Thread ${track.tid}` : `Stream ${track.stream_id}`;
      const item = node('div', text, 'row');
      const extra = track.kind === 'p2p' ? `→ GPU ${track.dst_device_id}` :
        track.kind === 'gpu' ? `Ctx ${track.context_id}` : '';
      const suffix = track.name.match(/ · Lane (\d+)$/);
      item.append(node('small', extra + (suffix ? ` /${suffix[1]}` : '')));
      item.title = `${track.name} · PID ${track.pid} · ${lane.events.length} 个事件`;
      rows.push({item, lane});
      container.append(item);
    }
  }
  element('trackCount').textContent = `${groups.reduce((count, group) => count + group.lanes.length, 0)} 轨`;
  element('toggle').disabled = !groups.length;
  element('toggle').textContent = groups.every(group => collapsed.has(group.key)) ? '展开' : '汇总';
  resize();
}

function applyFilters() {
  const query = search.value.trim().toLowerCase();
  const enabled = labels.map(label => !disabled.has(label.category) &&
    (!query || `${label.name} ${label.args.python_stack || ''}`.toLowerCase().includes(query)));
  const groupMap = new Map();
  const lanes = tracks.map((track, id) => {
    const cpu = track.kind === 'cpu';
    if (track.kind === 'trigger' || (pid.value && +pid.value !== track.pid)) return null;
    if (device.value && device.value !== (cpu ? 'cpu' : 'gpu') && device.value !== `gpu${track.device_id}`) return null;
    const name = cpu ? 'CPU' : `GPU ${track.device_id}`;
    const key = `${track.pid}/${name}`;
    if (!groupMap.has(key)) groupMap.set(key, {key, name, pid:track.pid, device:track.device_id, lanes:[], intervals:[]});
    const group = groupMap.get(key);
    const lane = {id, group, events:[]};
    group.lanes.push(lane);
    return lane;
  });
  filtered = [];
  for (const event of events) {
    const lane = lanes[event[2]];
    if (!lane || !enabled[event[3]]) continue;
    filtered.push(event);
    lane.events.push(event);
    const intervals = lane.group.intervals, last = intervals.at(-1);
    if (last && event[0] <= last.end) last.end = Math.max(last.end, endOf(event));
    else intervals.push({start:event[0], end:endOf(event), before:last ? last.before + last.end - last.start : 0});
  }
  groups = Array.from(groupMap.values()).filter(group => group.intervals.length);
  groups.sort((first, second) => (first.device ?? Infinity) - (second.device ?? Infinity) || first.pid - second.pid);
  for (const group of groups) {
    group.lanes = group.lanes.filter(lane => lane.events.length);
    group.lanes.sort((first, second) => {
      const one = tracks[first.id], two = tracks[second.id];
      return one.tid - two.tid || one.context_id - two.context_id || one.stream_id - two.stream_id;
    });
  }
  if (autoCollapse) {
    collapsed.clear();
    const rowSize = parseInt(getComputedStyle(document.documentElement).getPropertyValue('--row'));
    const visibleRows = groups.reduce((count, group) => count + group.lanes.length + 1, 0);
    if (groups.length > 1 && visibleRows * rowSize > scrollArea.clientHeight) {
      for (const group of groups) collapsed.add(group.key);
    }
  }
  element('empty').hidden = !!filtered.length;
  element('empty').firstElementChild.textContent = meta.events ? '没有符合筛选条件的事件' : '此记录中没有可展示的事件';
  element('reset').hidden = !meta.events;
  element('counts').textContent = `${groups.filter(group => group.device != null).length} GPU 组 · ${filtered.length.toLocaleString()} 事件`;
  element('next').disabled = element('prev').disabled = !filtered.length;
  selectEvent(null);
  scrollArea.scrollTop = 0;
  buildRows();
}

function visibleIndices(lane) {
  const first = lowerBound(lane.events, event => endOf(event) <= left && event[0] < left);
  const last = left + span === extent ? lane.events.length : lowerBound(lane.events, event => event[0] < left + span);
  return [first, last];
}

function coverage(intervals, limit) {
  const index = lowerBound(intervals, interval => interval.start < limit);
  if (!index) return 0;
  const last = intervals[index - 1];
  return last.before + Math.min(limit, last.end) - last.start;
}

function updateStats() {
  const stats = element('stats');
  stats.replaceChildren();
  for (const group of groups) {
    const active = coverage(group.intervals, left + span) - coverage(group.intervals, left);
    let count = 0;
    for (const lane of group.lanes) {
      const [start, end] = visibleIndices(lane);
      count += end - start;
    }
    const row = node('tr');
    for (const value of [group.name, group.pid, group.lanes.length, count.toLocaleString(), time(active)]) row.append(node('td', value));
    const cell = node('td'), bar = node('span', null, 'bar'), fill = node('i');
    const percent = active / span * 100;
    fill.style.width = `${percent}%`;
    if (group.device == null) fill.style.background = palette.sync[1];
    bar.append(fill);
    cell.append(bar, percent > 0 && percent < .01 ? '<0.01%' : percent.toFixed(2) + '%');
    row.append(cell);
    stats.append(row);
  }
}

function selectEvent(event) {
  selected = event;
  statsDirty = true;
  element('summary').hidden = element('note').hidden = !!event;
  element('detail').hidden = element('actions').hidden = !event;
  element('panelTitle').textContent = event ? '事件详情' : '窗口统计';
  const position = event ? lowerBound(filtered, item => item[0] < event[0]) : 0;
  const index = event ? filtered.indexOf(event, position) : -1;
  element('matches').textContent = event || search.value ? `${index + 1}/${filtered.length}` : '';
  schedule();
  if (!event) return;
  const [start, length, trackId, labelId, seq, correlation, graphId, graphNode] = event;
  const label = labels[labelId], track = tracks[trackId];
  const symbol = element('symbol');
  symbol.textContent = label.name;
  symbol.style.color = color(event);
  element('detail').scrollTop = 0;
  const properties = element('properties');
  properties.replaceChildren();
  function add(key, value, style) {
    const field = node('div', null, style);
    field.append(node('dt', key), node('dd', value));
    properties.append(field);
  }
  add('类型', palette[label.category][0]);
  add('开始', time(start, 9));
  add('持续时间', time(length, 9));
  add('PID', track.pid);
  add('轨道', track.name);
  add('事件序号', seq);
  if (correlation) add('Correlation ID', correlation);
  if (graphId) add('Graph ID', graphId);
  if (graphNode !== '0') add('Graph node', graphNode);
  for (const [key, value] of Object.entries(label.args)) {
    if (key !== 'python_stack') add(key, Array.isArray(value) ? value.join(' × ') : value);
  }
  if (label.args.python_stack) add('Python 调用栈', label.args.python_stack.split(' <- ').join('\n'), 'stack');
}

function navigate(direction) {
  if (!filtered.length) return;
  const position = selected ? lowerBound(filtered, event => event[0] < selected[0]) : 0;
  const index = selected ? filtered.indexOf(selected, position) : direction === 1 ? -1 : 0;
  const event = filtered[(index + direction + filtered.length) % filtered.length];
  const row = rows.find(item => item.group?.lanes.some(lane => lane.id === event[2]));
  if (row && collapsed.delete(row.group.key)) buildRows();
  const trackRow = rows.findIndex(item => item.lane?.id === event[2]);
  scrollArea.scrollTop = (trackRow + .5) * rowHeight - height / 2;
  selectEvent(event);
  if (event[0] < left || endOf(event) > left + span || event[1] / span * width < 6) focusEvent(event);
}

function resize() {
  const captionWidth = document.querySelector('.scale .caption').getBoundingClientRect().width;
  width = Math.max(1, Math.floor(scrollArea.clientWidth - captionWidth));
  height = scrollArea.clientHeight;
  rowHeight = parseInt(getComputedStyle(document.documentElement).getPropertyValue('--row'));
  for (const canvas of [chart, axis, mini]) {
    canvas.style.width = width + 'px';
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = canvas.clientHeight * ratio;
    canvas.getContext('2d').scale(ratio, ratio);
  }
  miniBars = new Uint32Array(Math.ceil(width / 3));
  for (const event of filtered) miniBars[Math.min(miniBars.length - 1, Math.floor(event[0] / extent * miniBars.length))]++;
  schedule();
}

function drawMini() {
  const context = mini.getContext('2d'), bottom = mini.clientHeight;
  context.clearRect(0, 0, width, bottom);
  const peak = miniBars.reduce((largest, value) => Math.max(largest, value), 1);
  const start = left / extent * width, end = (left + span) / extent * width;
  context.fillStyle = '#70a69f';
  miniBars.forEach((value, index) => {
    if (value) context.fillRect(index * 3, bottom - 7, 2, -Math.max(3, (bottom - 14) * Math.log1p(value) / Math.log1p(peak)));
  });
  context.fillStyle = '#080b0fc4';
  context.fillRect(0, 0, start, bottom);
  context.fillRect(end, 0, width - end, bottom);
  context.fillStyle = '#62dbb916';
  context.fillRect(start, 0, end - start, bottom);
  context.strokeStyle = '#68c4aa';
  context.strokeRect(start + .5, .5, Math.max(1, end - start - 1), bottom - 1);
  context.fillStyle = '#95e2cb';
  for (const edge of [start, end]) context.fillRect(Math.max(0, Math.min(edge - 2, width - 4)), bottom / 2 - 8, 4, 16);
  if (trigger) {
    context.fillStyle = color(trigger);
    context.fillRect(trigger[0] / extent * width, 0, 2, bottom);
  }
}

function pixel(ns) { return (ns - left) * width / span; }

function drawAxis(context) {
  const ruler = axis.getContext('2d');
  ruler.clearRect(0, 0, width, axis.clientHeight);
  ruler.font = '11px monospace';
  ruler.fillStyle = '#aab5c4';
  const desired = Math.max(1, span * 112 / width);
  const base = 10 ** Math.floor(Math.log10(desired));
  const step = [1, 2, 5, 10].find(multiplier => multiplier * base >= desired) * base;
  const triggerOffset = trigger ? pixel(trigger[0]) : -Infinity;
  for (let tick = Math.ceil(left / step) * step; tick < left + span; tick += step) {
    const offset = Math.round(pixel(tick));
    context.fillStyle = '#919db324';
    context.fillRect(offset, 0, 1, height);
    ruler.fillRect(offset, axis.clientHeight - 6, 1, 6);
    const text = time(tick, 9);
    const end = offset + ruler.measureText(text).width + 5;
    if (end < width && (triggerOffset < offset - 30 || triggerOffset > end + 30)) ruler.fillText(text, offset + 5, 21);
  }
  function marker(offset, text, ink) {
    const size = ruler.measureText(text).width + 12;
    const start = Math.max(0, Math.min(width - size, offset - size / 2));
    ruler.fillStyle = context.fillStyle = ink;
    context.fillRect(Math.floor(offset), 0, 1, height);
    ruler.fillRect(start, 5, size, 22);
    ruler.fillStyle = '#0b0e14';
    ruler.fillText(text, start + 6, 20);
  }
  if (trigger && trigger[0] >= left && trigger[0] <= left + span) marker(pixel(trigger[0]), 'Trigger', color(trigger));
  if (pointer && !drag) marker(pointer.offset, time(Math.round(left + pointer.offset / width * span), 9), '#c6d2e1');
}

function drawLane(context, lane, top, compact) {
  const [first, last] = visibleIndices(lane);
  const inset = compact ? 16 : 7;
  const blockHeight = rowHeight - 2 * inset;
  for (let index = first; index < last; index++) {
    const event = lane.events[index];
    const start = Math.max(0, pixel(event[0])), end = Math.min(width, pixel(endOf(event)));
    const size = Math.max(compact ? 1 : 2, end - start);
    context.fillStyle = color(event);
    context.fillRect(Math.min(start, width - 1), top + inset, size, blockHeight);
    if (last - first > width * 4 && size <= 2 && index + 1 < last && pixel(endOf(lane.events[index + 1])) < Math.floor(start) + 1) {
      const boundary = left + (Math.floor(start) + 1) / width * span;
      index = lowerBound(lane.events, item => endOf(item) < boundary) - 1;
    }
    if (compact) continue;
    if (size > 36) {
      context.save();
      context.beginPath();
      context.rect(start, top, size - 3, rowHeight);
      context.clip();
      context.fillStyle = '#10171e';
      context.fillText(labels[event[3]].name, start + 5, top + rowHeight / 2 + 4);
      context.restore();
    }
    if (event === selected || event === pointer?.event) {
      context.strokeStyle = '#fff';
      context.lineWidth = 2;
      context.strokeRect(start - 1, top + inset - 1, size + 2, blockHeight + 2);
    }
  }
}

function draw() {
  pending = false;
  const context = chart.getContext('2d');
  context.clearRect(0, 0, width, height);
  context.font = '12px monospace';
  const offset = scrollArea.scrollTop;
  const first = Math.floor(offset / rowHeight);
  for (let index = first; index < rows.length && index * rowHeight < offset + height; index++) {
    const {lane, group, item} = rows[index];
    const top = index * rowHeight - offset;
    const active = !!lane && !!selected && lane.id === selected[2];
    item.classList.toggle('active', active);
    context.fillStyle = group ? '#1c222a' : active ? '#172725' : index % 2 ? '#13171c' : '#101317';
    context.fillRect(0, top, width, rowHeight);
    context.fillStyle = '#262c34';
    context.fillRect(0, top + rowHeight - 1, width, 1);
    if (group) {
      for (const child of group.lanes) drawLane(context, child, top, !collapsed.has(group.key));
    } else drawLane(context, lane, top, false);
  }
  drawAxis(context);
  if (drag?.mode === 'range') {
    context.fillStyle = '#68e3c12d';
    context.fillRect(drag.start, 0, drag.current - drag.start, height);
  }
  drawMini();
  element('window').textContent = time(Math.min(duration, span));
  element('range').textContent = `${time(left, 9)} – ${time(Math.min(duration, left + span), 9)}`;
  element('minus').disabled = span === extent;
  element('plus').disabled = span === 1;
  if (!selected && statsDirty) updateStats();
  statsDirty = false;
}

function hitTest(offset, vertical) {
  const row = rows[Math.floor((vertical + scrollArea.scrollTop) / rowHeight)];
  if (!row) return null;
  const lanes = row.group ? row.group.lanes : [row.lane];
  for (let lane = lanes.length - 1; lane >= 0; lane--) {
    const list = lanes[lane].events;
    const index = lowerBound(list, event => pixel(event[0]) <= offset) - 1;
    const match = list[index];
    if (match && pixel(endOf(match)) >= offset - 2) return match;
    const next = list[index + 1];
    if (next && pixel(next[0]) < offset + 2) return next;
  }
  return null;
}

function clearHover() {
  pointer = null;
  element('tooltip').hidden = true;
  schedule();
}

function hover(input) {
  const bounds = chart.getBoundingClientRect();
  const offset = input.clientX - bounds.left;
  if (offset < 0 || offset > width) return clearHover();
  const event = hitTest(offset, input.clientY - bounds.top);
  pointer = {offset, event};
  const box = element('tooltip');
  box.hidden = !event;
  if (event) {
    element('tipName').textContent = labels[event[3]].name;
    element('tipName').style.color = color(event);
    element('tipTime').textContent = `${time(event[0], 9)}  ·  ${time(event[1], 9)}  ·  PID ${tracks[event[2]].pid}`;
    box.style.left = Math.max(4, Math.min(input.clientX + 14, innerWidth - box.offsetWidth - 8)) + 'px';
    box.style.top = Math.max(4, Math.min(input.clientY + 16, innerHeight - box.offsetHeight - 8)) + 'px';
  }
  schedule();
}

function handleGesture(surface, overview) {
  const position = input => Math.max(0, Math.min(width, input.clientX - chart.getBoundingClientRect().left));
  surface.addEventListener('pointerdown', input => {
    if (input.button !== 0 || input.clientX < chart.getBoundingClientRect().left) return;
    const start = position(input);
    let mode = input.shiftKey ? 'range' : 'pan';
    if (overview) {
      const from = left / extent * width, to = (left + span) / extent * width;
      mode = Math.abs(start - from) < 6 ? 'left' : Math.abs(start - to) < 6 ? 'right' :
        span < extent && start > from && start < to ? 'slide' : 'brush';
    }
    clearHover();
    drag = {mode, start, current:start, left, span, pointerId:input.pointerId};
    surface.setPointerCapture(input.pointerId);
  });
  surface.addEventListener('pointermove', input => {
    if (!drag) { if (!overview) hover(input); return; }
    if (drag.pointerId !== input.pointerId) return;
    const current = drag.current = position(input), delta = current - drag.start;
    const cursor = current / width * extent;
    if (drag.mode === 'pan') setRange(drag.left - delta / width * drag.span, drag.span);
    if (drag.mode === 'slide') setRange(drag.left + delta / width * extent, span);
    if (drag.mode === 'brush' && Math.abs(delta) > 2) setRange(Math.min(current, drag.start) / width * extent, Math.abs(delta) / width * extent);
    if (drag.mode === 'left') {
      const end = drag.left + drag.span;
      setRange(Math.min(end - 1, cursor), end - cursor);
    }
    if (drag.mode === 'right') setRange(drag.left, cursor - drag.left);
    schedule();
  });
  surface.addEventListener('pointerup', input => {
    if (drag?.pointerId !== input.pointerId) return;
    const current = position(input), length = Math.abs(current - drag.start);
    if (length < 3 && !overview) selectEvent(hitTest(current, input.clientY - chart.getBoundingClientRect().top));
    else if (length < 3 && drag.mode === 'brush') setRange(current / width * extent - span / 2, span);
    else if (drag.mode === 'range') setRange(left + Math.min(current, drag.start) / width * span, length / width * span);
    drag = null;
    schedule();
  });
  surface.addEventListener('lostpointercapture', () => { drag = null; schedule(); });
  surface.addEventListener('dblclick', input => {
    if (overview) setRange(0, extent);
    else if (selected && input.clientX >= chart.getBoundingClientRect().left) focusEvent(selected);
  });
}

handleGesture(scrollArea, false);
handleGesture(mini, true);
scrollArea.addEventListener('pointerleave', clearHover);
scrollArea.addEventListener('scroll', clearHover);
scrollArea.addEventListener('wheel', input => {
  const offset = input.clientX - chart.getBoundingClientRect().left;
  if (offset < 0) return;
  input.preventDefault();
  clearHover();
  if (Math.abs(input.deltaX) > Math.abs(input.deltaY)) setRange(left + input.deltaX / width * span, span);
  else zoom(Math.exp(Math.max(-1, Math.min(1, input.deltaY * .004))), offset / width);
}, {passive:false});

element('fit').onclick = () => setRange(0, extent);
element('toggle').onclick = () => {
  autoCollapse = false;
  const expand = groups.every(group => collapsed.has(group.key));
  for (const group of groups) {
    if (expand) collapsed.delete(group.key);
    else collapsed.add(group.key);
  }
  buildRows();
};
element('plus').onclick = () => zoom(.5);
element('minus').onclick = () => zoom(2);
element('prev').onclick = () => navigate(-1);
element('next').onclick = () => navigate(1);
element('close').onclick = () => selectEvent(null);
element('focus').onclick = () => focusEvent(selected);
element('reset').onclick = () => {
  search.value = pid.value = device.value = '';
  disabled.clear();
  for (const button of document.querySelectorAll('.legend button')) button.setAttribute('aria-pressed', 'true');
  applyFilters();
};
document.addEventListener('keydown', input => {
  if (input.altKey || input.metaKey || input.ctrlKey) return;
  if (input.key === 'Escape') { selectEvent(null); return; }
  if (input.key === 'Enter' && (input.target === search || input.target === scrollArea || input.target === document.body)) {
    if (!input.isComposing) navigate(input.shiftKey ? -1 : 1);
    return;
  }
  if (input.target.matches('input, select')) return;
  switch (input.key) {
    case '/': search.focus(); break;
    case '+': case '=': zoom(.5); break;
    case '-': zoom(2); break;
    case '0': setRange(0, extent); break;
    case 'ArrowLeft': setRange(left - span * .2, span); break;
    case 'ArrowRight': setRange(left + span * .2, span); break;
    default: return;
  }
  input.preventDefault();
});
for (const id of [...new Set(tracks.map(track => track.pid))].sort((one,two) => one - two)) pid.add(new Option(`PID ${id}`, id));
for (const id of [...new Set(tracks.map(track => track.device_id).filter(id => id != null))].sort((one,two) => one - two)) device.add(new Option(`GPU ${id}`, `gpu${id}`));
for (const [key, [title, ink]] of Object.entries(palette)) {
  if (key === 'trigger' || !labels.some(label => label.category === key)) continue;
  const button = node('button', title);
  button.prepend(node('span', '', 'dot'));
  button.style.setProperty('--color', ink);
  button.setAttribute('aria-pressed', 'true');
  button.onclick = () => {
    if (!disabled.delete(key)) disabled.add(key);
    button.setAttribute('aria-pressed', !disabled.has(key));
    applyFilters();
  };
  element('legend').lastElementChild.before(button);
}
if (trigger) {
  const jump = node('button', `触发 · ${time(trigger[0])}`);
  jump.style.color = color(trigger);
  jump.title = `${labels[trigger[3]].name} · PID ${tracks[trigger[2]].pid}`;
  jump.onclick = () => setRange(trigger[0] - extent / 20, extent / 10);
  element('legend').lastElementChild.before(jump);
}
element('filename').textContent = meta.file;
document.title = `${meta.file} · cprof Timeline`;
element('mode').textContent = meta.mode;
element('total').textContent = time(duration);
const warnings = [meta.capture_verdict || 'unknown'];
if (meta.dropped_events) warnings.push(`丢弃 ${meta.dropped_events}`);
if (meta.skipped_events) warnings.push(`跳过 ${meta.skipped_events}`);
element('quality').textContent = warnings.join(' · ');
element('quality').classList.toggle('warn', warnings.length > 1 || warnings[0] !== 'clean');
search.oninput = pid.onchange = device.onchange = applyFilters;
applyFilters();
new ResizeObserver(resize).observe(element('stage'));
