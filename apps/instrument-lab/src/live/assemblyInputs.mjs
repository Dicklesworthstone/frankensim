// Descriptor-driven controls for the generic assembly runtime.
let nextMount = 0;

/** Mount after client readiness. Reset the controls only after a native reset. */
export function mountAssemblyInputs(container, client, callbacks = {}) {
  const doc = container.ownerDocument;
  const mount = nextMount++;
  const make = (tag, className, text) => {
    const node = doc.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const root = make('section', 'assembly-inputs');
  root.append(make('h4', undefined, 'Assembly inputs'));
  const inputs = client.ready.inputs;
  root.append(make('p', 'muted', inputs.length
    ? 'Press Enter or leave a field to apply its value at the next simulation step. Units and targets come from the assembly.'
    : 'This assembly declares no interactive inputs.'));
  const fields = make('div', 'ld-fields');
  root.append(fields);
  container.append(root);
  const controls = [];
  let generation = 0;
  let disposed = false;

  for (const [index, descriptor] of inputs.entries()) {
    const { name, unit, target, port, width, default_value: initial } = descriptor;
    const id = 'assembly-input-' + mount + '-' + index;
    const field = make('div', 'field');
    const label = make('label', undefined, name + (unit ? ' (' + unit + ')' : ''));
    label.htmlFor = id;
    const details = make('p', 'muted', target + '.' + port);
    details.id = id + '-details';
    const input = make('input');
    input.type = 'number';
    input.step = 'any';
    input.id = id;
    input.name = name;
    const status = make('p', 'muted');
    status.id = id + '-status';
    status.setAttribute('role', 'status');
    status.setAttribute('aria-live', 'polite');
    input.setAttribute('aria-describedby', details.id + ' ' + status.id);
    const reason = width !== 1
      ? 'Unavailable: this input has width ' + width + '; only scalar inputs can be edited.'
      : !Number.isFinite(initial) ? 'Unavailable: this input has no finite default value.' : '';
    let accepted = initial;
    const reset = () => {
      accepted = initial;
      input.value = Number.isFinite(initial) ? String(initial) : '';
      input.disabled = Boolean(reason);
      input.removeAttribute('aria-invalid');
      status.textContent = reason || 'Default value.';
    };
    const refuse = (message) => {
      input.value = String(accepted);
      input.setAttribute('aria-invalid', 'true');
      status.textContent = 'Not applied: ' + message;
      callbacks.onRefusal?.(name, message);
    };
    const apply = async () => {
      if (disposed || input.disabled) return;
      const raw = input.value.trim();
      const value = Number(raw);
      if (!raw || !Number.isFinite(value)) {
        refuse('Enter a finite number; the last accepted value is unchanged.');
        return;
      }
      const version = generation;
      input.disabled = true;
      input.removeAttribute('aria-invalid');
      status.textContent = 'Applying…';
      try {
        await client.setInput(name, value);
      } catch (error) {
        if (!disposed && version === generation) {
          refuse(error instanceof Error ? error.message : String(error));
        }
        return;
      } finally {
        if (!disposed && version === generation) input.disabled = false;
      }
      if (disposed || version !== generation) return;
      accepted = value;
      input.value = String(value);
      status.textContent = 'Accepted; applies at the next simulation step.';
      callbacks.onApplied?.(name, value);
    };
    const keydown = (event) => {
      if (event.key === 'Enter') {
        event.preventDefault();
        return apply();
      }
    };
    input.addEventListener('change', apply);
    input.addEventListener('keydown', keydown);
    reset();
    field.append(label, details, input, status);
    fields.append(field);
    controls.push({ reset, input, apply, keydown });
  }

  return {
    resetToDefaults() {
      if (disposed) return;
      generation += 1;
      for (const control of controls) control.reset();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      generation += 1;
      for (const { input, apply, keydown } of controls) {
        input.removeEventListener('change', apply);
        input.removeEventListener('keydown', keydown);
      }
      root.remove();
    },
  };
}
