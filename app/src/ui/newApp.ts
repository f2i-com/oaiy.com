/**
 * The "New SoftN app" dialog: a name, what to start from (a small working
 * task list, a blank page, or one of the example apps), and where it goes (a
 * project of its own, or a folder of the open project).
 */
import { h } from './dom';
import { icon } from './icons';
import { modal } from './modal';

export interface NewAppChoice {
  name: string;
  /** 'starter', 'blank', or an example's slug. */
  start: string;
  where: 'project' | 'folder';
  /** For where === 'folder'. */
  folder: string;
}

export interface Template {
  id: string;
  name: string;
  label?: string;
  description: string;
  icon: string;
}

const slug = (name: string) => name.trim().replace(/[^\w.-]+/g, '-').replace(/^-+|-+$/g, '').toLowerCase() || 'app';

/** Show the installed release, even when the optional preview was installed separately. */
function runtimeLabel(): HTMLElement {
  const label = h('span.template-runtime');
  void fetch(`${import.meta.env.BASE_URL}softn/SOURCE.json`, { cache: 'no-store' })
    .then(r => r.ok ? r.json() : null)
    .then(source => {
      if (typeof source?.release === 'string' && /^v\d+\.\d+\.\d+$/.test(source.release)) {
        label.textContent = `SoftN ${source.release}`;
      }
    })
    .catch(() => { /* A runtime is optional when creating and exporting. */ });
  return label;
}

export function newAppDialog(options: {
  projectName: string;
  /** Starters shown without opening the example gallery. */
  templates: Template[];
  /** Complete example apps, in a section that opens on demand. */
  examples: Template[];
  /** Why a folder will not do (it holds an app already, say), or null. */
  folderProblem: (folder: string, start: string) => string | null;
}): Promise<NewAppChoice | null> {
  const name = h('input', { type: 'text', value: 'My app', spellcheck: false, autocomplete: 'off' }) as HTMLInputElement;
  const folder = h('input', { type: 'text', value: 'my-app', spellcheck: false, autocomplete: 'off' }) as HTMLInputElement;
  let folderEdited = false;
  const error = h('p.modal-error', { role: 'alert' });
  folder.addEventListener('input', () => {
    folderEdited = true;
    error.textContent = '';
  });

  // What to start from: cards that work as radio buttons.
  let start = options.templates[0]?.id ?? 'starter';
  const galleryTitle = h('span', 'Browse examples');
  const card = (t: Template) =>
    h(
      'label.template-card',
      { 'data-template': t.id, title: t.description },
      h('input', { type: 'radio', name: 'template', value: t.id, checked: t.id === start, onchange: () => {
        start = t.id;
        galleryTitle.textContent = options.examples.some(e => e.id === start) ? `Example · ${t.name}` : 'Browse examples';
        error.textContent = '';
        // A name still at its default follows the example chosen.
        if (name.dataset.edited !== 'yes') {
          name.value = t.id === 'starter' || t.id === 'blank' ? 'My app' : t.name;
          if (!folderEdited) folder.value = slug(name.value);
        }
      } }),
      h('span.template-icon', icon(t.icon)),
      h('span.template-text', h('strong', t.label ?? t.name), h('span.template-description', t.label ? t.name : t.description)),
      h('span.template-check', icon('check')),
    );
  const examples = h(
    'details.template-examples',
    h('summary', icon('chevron-right'), galleryTitle, h('span.template-count', `${options.examples.length}`)),
    h('div.template-grid.examples-grid', ...options.examples.map(card)),
  ) as HTMLDetailsElement;
  name.addEventListener('input', () => {
    name.dataset.edited = 'yes';
    error.textContent = '';
    if (!folderEdited) folder.value = slug(name.value);
  });

  let where: NewAppChoice['where'] = 'project';
  const folderRow = h('label.modal-field.folder-field', h('span', 'Folder path'), folder);
  folderRow.hidden = true;
  const place = (value: NewAppChoice['where'], label: string, hint: string) =>
    h(
      'label.where-option',
      h('input', { type: 'radio', name: 'where', value, checked: value === where, onchange: () => {
        where = value;
        folderRow.hidden = value !== 'folder';
        error.textContent = '';
        if (value === 'folder') {
          folder.focus();
          folder.select();
        }
      } }),
      h('span', h('strong', label), h('span.where-hint', hint)),
    );

  return modal<NewAppChoice>({
    title: 'New SoftN app',
    message: 'Choose a starting point. Your app opens in Preview.',
    wide: true,
    focus: name,
    body: [
      h('div.app-name', h('label.modal-field', h('span', 'App name'), name), runtimeLabel()),
      h('fieldset.template-start', h('legend', 'Template'), h('div.template-grid', ...options.templates.map(card)), options.examples.length ? examples : null),
      h(
        'fieldset.where',
        h('legend', 'Location'),
        place('project', 'New project', 'Separate workspace'),
        place('folder', 'Current project', `Folder in ${options.projectName}`),
        folderRow,
      ),
      error,
    ],
    ok: {
      label: 'Create app',
      value: () => {
        const chosen = name.value.trim();
        if (!chosen) {
          error.textContent = 'Give the app a name.';
          name.focus();
          return undefined;
        }
        const dir = folder.value.trim().replace(/^\/+|\/+$/g, '');
        if (where === 'folder') {
          const problem = !dir ? 'Name the folder for the app.' : options.folderProblem(dir, start);
          if (problem) {
            error.textContent = problem;
            folder.focus();
            return undefined;
          }
        }
        return { name: chosen, start, where, folder: dir };
      },
    },
  });
}
