import type { RuntimeInputDescriptor } from './assemblyRuntime.mjs';

export interface AssemblyInputClient {
  readonly ready: { readonly inputs: readonly RuntimeInputDescriptor[] };
  setInput(name: string, value: number): Promise<unknown>;
}

export interface AssemblyInputCallbacks {
  onApplied?(name: string, value: number): void;
  onRefusal?(name: string, message: string): void;
}

export interface AssemblyInputControls {
  /** Update the fields after the caller has completed a native runtime reset. */
  resetToDefaults(): void;
  dispose(): void;
}

export declare function mountAssemblyInputs(
  container: HTMLElement,
  client: AssemblyInputClient,
  callbacks?: AssemblyInputCallbacks,
): AssemblyInputControls;
