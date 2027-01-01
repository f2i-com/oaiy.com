/**
 * Tool calls as the chat shows them: in plain words, with an icon, what they
 * worked on, and how long they took.
 */
import type { ToolCall } from '../../agent/protocol';

/** Each tool in plain words, and its icon. */
const TOOLS: Record<string, [string, string]> = {
  read_file: ['Read', 'file-text'],
  write_file: ['Wrote', 'pencil'],
  append_file: ['Added to', 'pencil'],
  edit_file: ['Edited', 'pencil'],
  apply_patch: ['Patched files', 'pencil'],
  ask_user_question: ['Asked you', 'message'],
  exit_plan_mode: ['Presented plan', 'list'],
  rename_file: ['Renamed', 'pencil'],
  copy_file: ['Copied', 'copy'],
  delete_file: ['Deleted', 'trash'],
  list_files: ['Listed files', 'folder'],
  file_info: ['Looked at', 'info'],
  search_file: ['Searched', 'search'],
  grep: ['Searched for', 'search'],
  glob: ['Found files', 'search'],
  code_run: ['Ran code', 'terminal'],
  sandbox_shell: ['Ran', 'terminal'],
  web_fetch: ['Read the page', 'globe'],
  web_search: ['Searched the web for', 'search'],
  browser: ['Used the browser', 'globe'],
  present_file: ['Showed', 'eye'],
  view_image: ['Looked at', 'image'],
  generate_image: ['Made a picture', 'image'],
  edit_image: ['Edited image', 'image'],
  generate_video: ['Made a video', 'video'],
  generate_speech: ['Made speech', 'music'],
  create_voice: ['Made a voice', 'mic'],
  generate_music: ['Made music', 'music'],
  generate_sound_effect: ['Made a sound', 'music'],
  generate_3d_model: ['Made a 3D model', 'cube'],
  remove_background: ['Cut out', 'image'],
  upscale_image: ['Enlarged', 'image'],
  upscale_video: ['Upscaled video', 'video'],
  review_frame: ['Reviewed', 'eye'],
  review_video: ['Verified video', 'video'],
  media_info: ['Looked at', 'video'],
  inspect_video: ['Inspected video', 'video'],
  check_lipsync: ['Checked lip-sync', 'mic'],
  apply_lipsync: ['Synced lips', 'video'],
  video_project: ['Edited timeline', 'video'],
  video_frames: ['Took frames from', 'video'],
  video_split: ['Split', 'video'],
  media_compose: ['Put together', 'video'],
  softn_docs: ['Read SoftN docs', 'file-text'],
  softn_components: ['Looked up components', 'app'],
  softn_examples: ['SoftN examples', 'app'],
  softn_check: ['Checked the app', 'app'],
  softn_inspect: ['Inspected the app', 'app'],
  softn_interact: ['Used the app', 'app'],
  softn_import: ['Unpacked', 'package'],
  sqlite_list_databases: ['Listed databases', 'table'],
  sqlite_schema: ['Inspected SQLite schema', 'table'],
  sqlite_query: ['Queried SQLite', 'table'],
  sqlite_execute: ['Updated SQLite', 'table'],
  find_tools: ['Looked up tools', 'search'],
  use_tool: ['Ran tool', 'wrench'],
  guide: ['Read guide', 'file-text'],
  page_check: ['Checked the page', 'globe'],
  page_inspect: ['Inspected the page', 'globe'],
  page_interact: ['Used the page', 'globe'],
  preview_screenshot: ['Took a screenshot', 'image'],
  preview_viewport: ['Set the screen size', 'app'],
  delegate: ['Sub-agents', 'users'],
  update_plan: ['Updated the plan', 'list'],
  send_text_message: ['Texted', 'message'],
  end_call: ['Ended the call', 'phone-off'],
  request_appointment: ['Requested a booking', 'calendar'],
  check_dog_walk: ['Checked walk availability', 'calendar'],
  book_dog_walk: ['Submitted a walk booking', 'calendar'],
  check_appointment: ['Checked appointment availability', 'calendar'],
  book_appointment: ['Submitted an appointment booking', 'calendar'],
  lookup_business_data: ['Looked up', 'search'],
  remember: ['Remembered', 'user'],
  earlier_conversations: ['Looked back', 'clock'],
  phone_conversations: ['Phone conversations', 'phone'],
  caller_notes: ['Caller notes', 'user'],
  tell_agent: ['Told an agent', 'message'],
  start_outreach: ['Started an outreach', 'phone'],
  outreach_status: ['Outreach progress', 'list'],
  outreach_pause: ['Paused an outreach', 'clock'],
  outreach_resume: ['Resumed an outreach', 'refresh'],
  outreach_stop: ['Stopped an outreach', 'stop'],
  outreach_results: ['Outreach results', 'table'],
  record_result: ['Recorded the result', 'check'],
  calendar_free_times: ['Free times', 'calendar'],
  calendar_list: ['The calendar', 'calendar'],
  calendar_book: ['Booked', 'calendar'],
  calendar_change: ['Changed a booking', 'calendar'],
  flow_nodes: ['Flow nodes', 'flow'],
  flow_list: ['Listed flows', 'flow'],
  flow_read: ['Read a flow', 'flow'],
  flow_write: ['Wrote a flow', 'flow'],
  flow_run: ['Ran a flow', 'flow'],
  flow_runs: ['Looked at flow runs', 'flow'],
  flow_run_status: ['Checked a flow run', 'flow'],
  flow_run_stop: ['Stopped a flow run', 'stop'],
  triggers_list: ['Looked at what starts flows', 'flow'],
  trigger_set: ['Set what starts a flow', 'flow'],
  trigger_delete: ['Removed what starts a flow', 'flow'],
  transcribe: ['Transcribed', 'mic'],
  transcribe_audio: ['Transcribed', 'mic'],
  // OAIY itself, through OAIY Desktop's control API.
  status: ["Checked OAIY's status", 'activity'],
  setup_status: ['Checked the setup', 'settings'],
  setup_finish: ['Finished the setup', 'check'],
  models_list: ['Looked at the models', 'cpu'],
  model_download_status: ['Checked the downloads', 'arrow-down'],
  model_set_default: ['Chose a model', 'cpu'],
  model_download_plan: ['Checked what a model needs', 'arrow-down'],
  model_download: ['Started a download', 'arrow-down'],
  engine_start: ['Started the engine', 'power'],
  engine_stop: ['Stopped the engine', 'power'],
  engine_restart: ['Restarted the engine', 'refresh'],
  ai_sources_list: ['Looked at the AI sources', 'sparkle'],
  network_status: ['Looked at OAIY Network', 'network'],
  network_setup: ['Changed OAIY Network', 'network'],
  network_pair: ['Asked to pair a computer', 'network'],
  network_approve: ['Answered a pairing request', 'network'],
  network_unpair: ['Unpaired a computer', 'unlink'],
  network_use_service: ['Chose where a service runs', 'network'],
  network_pin: ['Pinned a model', 'network'],
  agent_model_set: ["Chose the Agent's model", 'sparkle'],
  chatgpt_sign_in: ['Started the ChatGPT sign-in', 'user'],
  chatgpt_sign_out: ['Signed out of ChatGPT', 'user'],
  services_list: ['Looked at the services', 'server'],
  service_logs: ["Read a service's log", 'file-text'],
  service_install: ['Installed a service', 'server'],
  service_start: ['Started a service', 'power'],
  service_stop: ['Stopped a service', 'power'],
  service_uninstall: ['Removed a service', 'trash'],
  plugins_list: ['Looked at the plugins', 'plug'],
  plugin_catalog: ['Looked at the plugin catalog', 'plug'],
  plugin_settings_get: ["Read a plugin's settings", 'settings'],
  plugin_settings_set: ["Changed a plugin's settings", 'settings'],
  plugin_setup_status: ["Checked a plugin's setup", 'list'],
  plugin_setup_open: ['Showed you a setup step', 'eye'],
  plugin_setup_step_done: ['Marked a setup step done', 'check'],
  plugin_setup_finish: ["Finished a plugin's setup", 'check'],
  plugin_install: ['Installed a plugin', 'plug'],
  plugin_enable: ['Switched a plugin on', 'power'],
  plugin_disable: ['Switched a plugin off', 'power'],
  plugin_restart: ['Restarted a plugin', 'refresh'],
  plugin_uninstall: ['Removed a plugin', 'trash'],
  plugin_command: ['Sent a plugin a command', 'send'],
  flows_list: ['Listed flows', 'flow'],
  flow_get: ['Read a flow', 'flow'],
  flow_create: ['Made a flow', 'flow'],
  flow_update: ['Changed a flow', 'flow'],
  flow_delete: ['Deleted a flow', 'trash'],
  calendar_settings_get: ['Read the calendar settings', 'calendar'],
  calendar_settings_set: ['Changed the calendar settings', 'calendar'],
  link_status: ['Checked the FormLogic link', 'link'],
  link_sync_now: ['Synced with FormLogic', 'refresh'],
  contacts_list: ['Looked at the contacts', 'users'],
  contact_get: ['Read a contact', 'user'],
  contact_set: ['Changed a contact', 'pencil'],
  contact_forget_fact: ['Forgot something remembered', 'trash'],
  ui_open: ['Showed you a page in OAIY', 'eye'],
  logs_tail: ['Read a log', 'file-text'],
};

/** OAIY's own tool given a prefix (another of the conversation's tools had its name) is that tool. */
const own = (name: string): string => (name.startsWith('oaiy_') && TOOLS[name.slice(5)] ? name.slice(5) : name);

/** The titles OAIY Desktop gives its tools (from its MCP list): the name a tool the app does not know reads by. */
const TITLES = new Map<string, string>();

/** Keep the titles OAIY Desktop gave its tools, by name. */
export function rememberToolTitles(tools: Iterable<{ name: string; title?: string }>): void {
  for (const t of tools) if (t.title) TITLES.set(t.name, t.title);
}

/** The names of the computers paired over OAIY Network, by their node id, as the desktop last listed them. */
const COMPUTERS = new Map<string, string>();

/** Keep the paired computers' names, by node id (from the desktop's list of their models): a call names them so. */
export function rememberComputers(computers: Iterable<{ node: string; nodeName: string }>): void {
  for (const c of computers) if (c.nodeName) COMPUTERS.set(c.node, c.nodeName);
}

/** A paired computer by its node id: its name where it is known, else the id as the call gave it. */
const computer = (node: string): string => COMPUTERS.get(node) ?? node;

/**
 * A model as a call names it, in words: a paired computer's (`engine:<group>:node.<id>/<model>`) as "<model> on <its
 * name>" ("on a paired computer" when its name is not known); any other as it is.
 */
function modelWords(id: string): string {
  const m = /^engine:[\w-]+:node\.([A-Za-z0-9]{1,64})\/(.+)$/.exec(id);
  if (!m) return id;
  const name = COMPUTERS.get(m[1]);
  return `${m[2]} on ${name ?? 'a paired computer'}`;
}

/**
 * A tool's name in plain words ("Read", "Ran code"); a flow's own tool as its name reads. With the call's `input`,
 * as what it did reads (a pin let go, a request denied).
 */
export function toolLabel(name: string, input?: Record<string, unknown>): string {
  const base = own(name);
  if (input) {
    switch (base) {
      case 'network_setup': if (input.enabled === false) return 'Switched off OAIY Network'; break;
      case 'network_pin': if (input.pin === false) return 'Let a pinned model go'; break;
      case 'network_approve': return input.approve === false ? 'Denied a pairing request' : 'Approved a pairing request';
      case 'network_pair':
        if (input.codeConfirmed === true) return 'Confirmed a pairing code';
        if (input.codeConfirmed === false) return 'Gave up a pairing';
        if (typeof input.pairingId === 'string' && !input.node && !input.address) return 'Waited for a pairing';
        break;
    }
  }
  const known = TOOLS[base]?.[0];
  if (known) return known;
  const titled = TITLES.get(name) ?? TITLES.get(base);
  if (titled) return titled;
  const words = name.replace(/[_-]+/g, ' ').trim();
  return words ? words[0].toUpperCase() + words.slice(1) : 'Tool';
}

/** The words the labels begin with, as what is being done ("Wrote" → "Writing"), for a call still being written or running. */
const DOING: Record<string, string> = {
  Added: 'Adding', Answered: 'Answering', Approved: 'Approving', Asked: 'Asking', Booked: 'Booking', Changed: 'Changing',
  Checked: 'Checking', Chose: 'Choosing', Confirmed: 'Confirming', Cut: 'Cutting', Deleted: 'Deleting', Denied: 'Denying',
  Edited: 'Editing', Ended: 'Ending', Enlarged: 'Enlarging', Fetched: 'Fetching', Finished: 'Finishing', Forgot: 'Forgetting',
  Found: 'Finding', Gave: 'Giving', Inspected: 'Inspecting', Installed: 'Installing', Let: 'Letting', Listed: 'Listing',
  Looked: 'Looking', Made: 'Making', Marked: 'Marking', Patched: 'Patching', Paused: 'Pausing', Pinned: 'Pinning', Presented: 'Presenting', Put: 'Putting', Queried: 'Querying', Ran: 'Running',
  Read: 'Reading', Recorded: 'Recording', Remembered: 'Remembering', Removed: 'Removing', Renamed: 'Renaming', Requested: 'Requesting',
  Restarted: 'Restarting', Resumed: 'Resuming', Reviewed: 'Reviewing', Searched: 'Searching', Sent: 'Sending', Set: 'Setting',
  Showed: 'Showing', Signed: 'Signing', Split: 'Splitting', Started: 'Starting', Stopped: 'Stopping', Switched: 'Switching',
  Synced: 'Syncing', Texted: 'Texting', Told: 'Telling', Took: 'Taking', Transcribed: 'Transcribing', Unpacked: 'Unpacking',
  Unpaired: 'Unpairing', Updated: 'Updating', Used: 'Using', Waited: 'Waiting', Wrote: 'Writing',
};

/**
 * A tool's name as what is being done ("Writing", "Running code", "Using phone conversations"): for a call being
 * written, or running, where toolLabel says what it did once it has.
 */
export function toolDoing(name: string, input?: Record<string, unknown>): string {
  const label = toolLabel(name, input);
  const [first, ...rest] = label.split(' ');
  const doing = DOING[first];
  if (doing) return [doing, ...rest].join(' ');
  // (a label that names the tool, not what it did: "Phone conversations", a flow's own tool)
  return `Using ${/^\p{Lu}[\p{Ll}-]*$/u.test(first) ? label[0].toLowerCase() + label.slice(1) : label}`;
}

/**
 * What an agent is doing, as a line ("network_pair node-1"): a tool's name at its start in plain words, as the
 * chat writes it (a sub-agent's activity, the step in progress).
 */
export function activityText(text: string): string {
  const [first, ...rest] = text.split(' ');
  if (!first || !(TOOLS[own(first)] || TITLES.has(first))) return text;
  return [toolLabel(first), ...rest].join(' ');
}

/** A tool's icon's name. */
export function toolIcon(name: string): string {
  return TOOLS[own(name)]?.[1] ?? (name.startsWith('flow') ? 'flow' : name.startsWith('softn') ? 'app' : 'wrench');
}

/** What a call worked on, in a few words: the file, the command, the search. */
export function summarizeCall(call: ToolCall): string {
  const i = call.input;
  const s = (k: string) => (typeof i[k] === 'string' ? String(i[k]) : '');
  switch (own(call.name)) {
    case 'read_file': case 'write_file': case 'append_file': case 'edit_file': case 'delete_file': case 'list_files': return s('path') || '/';
    case 'rename_file': case 'copy_file': return s('from') && s('to') ? `${s('from')} → ${s('to')}` : s('from') || s('to');
    case 'review_frame': case 'review_video': return `${s('path')}${i.accept === true ? ' (accept)' : ''}`;
    case 'grep': return `${s('pattern')}${s('path') ? ` in ${s('path')}` : ''}`;
    case 'glob': return s('pattern');
    case 'sandbox_shell': return s('command').split('\n')[0];
    case 'code_run': return `${s('language') || 'javascript'}${s('file') ? ` ${s('file')}` : ''}`;
    case 'web_fetch': return s('url') || (Array.isArray(i.urls) ? i.urls.join(', ') : '');
    case 'web_search': return s('query');
    case 'browser': return [s('action'), s('url') || s('target') || s('key'), s('action') === 'fill' || s('action') === 'find' ? `"${s('text')}"` : ''].filter(Boolean).join(' ');
    case 'delegate': return Array.isArray(i.tasks) ? `${i.tasks.length} task${i.tasks.length === 1 ? '' : 's'}` : '';
    case 'present_file': case 'view_image': case 'file_info': case 'search_file': return s('path');
    case 'softn_import': return s('path');
    case 'softn_check': case 'softn_inspect': return s('app');
    case 'softn_interact': return Array.isArray(i.actions) ? i.actions.filter((a): a is Record<string, unknown> => !!a && typeof a === 'object').map((a) => Object.entries(a).filter(([k]) => k !== 'nth').map(([k, v]) => (k === 'value' ? `"${v}"` : `${k} ${typeof v === 'string' ? `"${v}"` : v}`)).join(' ')).join(', ') : '';
    case 'softn_docs': return s('search') ? `search: ${s('search')}` : s('topic') || s('section') || 'map';
    case 'softn_components': return Array.isArray(i.names) ? i.names.join(', ') : s('names');
    case 'softn_examples': return [s('name'), s('file'), s('install_to') && `→ ${s('install_to')}`].filter(Boolean).join(' ') || 'list';
    case 'sqlite_list_databases': return s('app');
    case 'sqlite_schema': return [s('database'), s('table'), s('app')].filter(Boolean).join(' · ');
    case 'sqlite_query': case 'sqlite_execute': return [s('database'), s('sql').replace(/\s+/g, ' ').trim().slice(0, 72)].filter(Boolean).join(' · ');
    case 'find_tools': return s('query') || 'all';
    case 'use_tool': return s('name');
    case 'guide': return s('topic');
    case 'apply_patch': {
      const files = [...s('patch').matchAll(/^\*\*\* (?:Add File|Update File|Delete File): (.+)$/gm)].map((m) => m[1]!.trim());
      return files.length <= 2 ? files.join(', ') : `${files[0]} +${files.length - 1} more`;
    }
    case 'exit_plan_mode': return s('title');
    case 'lookup_business_data': return s('question');
    case 'check_dog_walk':
    case 'book_dog_walk': return [s('dogName'), s('date'), s('time')].filter(Boolean).join(' · ');
    case 'check_appointment':
    case 'book_appointment': return [s('date'), s('time')].filter(Boolean).join(' · ');
    case 'request_appointment': return [s('service'), s('date'), s('time')].filter(Boolean).join(' · ');
    case 'remember': return s('name') || s('fact');
    case 'earlier_conversations': return s('words');
    case 'end_call': return i.silent === true ? 'hung up without a word' : s('goodbye');
    case 'start_outreach': return [s('kind'), Array.isArray(i.people) ? `${i.people.length} ${i.people.length === 1 ? 'person' : 'people'}` : '', s('name')].filter(Boolean).join(' · ');
    case 'outreach_status': case 'outreach_pause': case 'outreach_resume': case 'outreach_stop': return s('id');
    case 'outreach_results': return [s('id'), s('format')].filter(Boolean).join(' · ');
    case 'record_result': {
      const answers = i.answers && typeof i.answers === 'object' ? Object.entries(i.answers as Record<string, unknown>).map(([k, v]) => `${k}: ${v === true ? 'yes' : v === false ? 'no' : String(v)}`) : [];
      return [s('outcome').replace(/_/g, ' '), ...answers].filter(Boolean).join(' · ');
    }
    case 'calendar_free_times': return s('day') || s('from');
    case 'generate_image': case 'generate_video': case 'generate_music': case 'generate_sound_effect': case 'generate_3d_model': return s('path') || s('output') || '';
    case 'edit_image': return s('output') && s('path') && s('output') !== s('path') ? `${s('path')} → ${s('output')}` : s('output') || s('path') || '';
    case 'remove_background': case 'upscale_image': case 'upscale_video': case 'media_info': case 'inspect_video': case 'check_lipsync': case 'apply_lipsync': case 'video_frames': case 'video_split': return s('path') || s('input') || '';
    case 'video_project': return [s('action').replace(/_/g, ' '), s('op'), s('scene_id') || s('track_id') || s('overlay_id') || s('project')].filter(Boolean).join(' · ');
    // OAIY itself: which plugin, service, model or page.
    case 'plugin_setup_open': case 'plugin_setup_step_done': return [s('pluginId'), s('stepId')].filter(Boolean).join(' · ');
    case 'plugin_setup_status': case 'plugin_settings_get': case 'plugin_setup_finish': return s('pluginId');
    case 'plugin_settings_set': return [s('pluginId'), i.settings && typeof i.settings === 'object' ? Object.keys(i.settings).join(', ') : ''].filter(Boolean).join(' · ');
    case 'plugin_command': return [s('pluginId'), s('command')].filter(Boolean).join(' · ');
    case 'plugin_enable': case 'plugin_disable': case 'plugin_restart': case 'plugin_uninstall':
    case 'service_install': case 'service_start': case 'service_stop': case 'service_uninstall': case 'service_logs':
    case 'flow_get': case 'flow_delete': return s('id');
    case 'plugin_install': return s('source').split(/[\\/]/).filter(Boolean).pop() ?? '';
    case 'models_list': return s('group');
    case 'model_set_default': return [s('group'), modelWords(s('model'))].filter(Boolean).join(' → ');
    case 'model_download': case 'model_download_plan': return s('catalogId');
    case 'agent_model_set': {
      // (a paired computer's model is the engine's, there: said as that model on that computer)
      if (s('source') === 'engine' && modelWords(s('model')) !== s('model')) return modelWords(s('model'));
      return [s('source') === 'chatgpt' ? 'ChatGPT' : s('source') === 'engine' ? 'the engine' : s('source'), s('provider'), s('model')].filter(Boolean).join(' · ');
    }
    // OAIY Network: which computer, what changed.
    case 'network_setup': {
      const way = (k: string, yes: string, no: string) => (i[k] === true ? yes : i[k] === false ? no : '');
      return [way('enabled', 'on', 'off'), way('uses', 'uses others', 'uses none'), way('lends', 'lends itself', 'lends nothing'), way('shareModels', 'shares model files', 'keeps model files'), s('name')].filter(Boolean).join(' · ');
    }
    case 'network_pair': return s('node') || s('address') || (s('pairingId') ? `waiting · ${s('pairingId')}` : '');
    case 'network_approve': return [i.approve === false ? 'denied' : 'approved', s('id')].filter(Boolean).join(' · ');
    case 'network_unpair': return computer(s('node'));
    case 'network_use_service': return `${s('service') || 'service'} → ${s('node') ? computer(s('node')) : 'this computer'}`;
    case 'network_pin': return [modelWords(s('model')), i.pin === false ? 'let go' : 'kept loaded'].filter(Boolean).join(' · ');
    case 'flows_list': return s('node') ? `on ${computer(s('node'))}` : '';
    case 'flow_create': case 'flow_update': return s('id') || (i.flow && typeof i.flow === 'object' && typeof (i.flow as Record<string, unknown>).name === 'string' ? String((i.flow as Record<string, unknown>).name) : '');
    case 'flow_run_status': case 'flow_run_stop': case 'trigger_delete': return s('id');
    case 'flow_run': return [s('id'), s('node') && `on ${computer(s('node'))}`].filter(Boolean).join(' ');
    case 'ui_open': return [s('view'), s('contact')].filter(Boolean).join(' · ');
    case 'contacts_list': return s('q');
    case 'contact_get': return s('number');
    case 'contact_set': return [s('number'), s('name'), typeof i.notes === 'string' ? 'notes' : ''].filter(Boolean).join(' · ');
    case 'contact_forget_fact': return [s('number'), typeof i.index === 'number' ? `#${i.index}` : ''].filter(Boolean).join(' · ');
    case 'logs_tail': return s('source');
    case 'calendar_settings_set': return Object.keys(i).join(', ');
    default: return '';
  }
}

/** The prompt a picture, clip or sound is made from, shown on its card without opening it. */
export function mediaPrompt(call: ToolCall): string {
  if (!/^generate_(image|video|speech|music)$/.test(call.name)) return '';
  const i = call.input;
  const text = [i.prompt, call.name === 'generate_speech' ? i.input : null, i.lyrics].filter((v): v is string => typeof v === 'string' && !!v.trim());
  return text.join('\n\n');
}

/** How long something took, short: "340 ms", "2.4 s", "1 min 5 s". */
export function duration(ms: number): string {
  if (ms < 1000) return `${Math.max(1, Math.round(ms))} ms`;
  if (ms < 10_000) return `${(ms / 1000).toFixed(1)} s`;
  if (ms < 60_000) return `${Math.round(ms / 1000)} s`;
  const s = Math.round(ms / 1000);
  return `${Math.floor(s / 60)} min${s % 60 ? ` ${s % 60} s` : ''}`;
}

/** A tool's arguments, a line each: a string as it is (it may be a whole file), anything else as JSON. */
export function argLines(input: Record<string, unknown>): Array<{ key: string; value: string; block: boolean }> {
  return Object.entries(input).map(([key, value]) => {
    const text = typeof value === 'string' ? value : JSON.stringify(value, null, 2) ?? String(value);
    return { key, value: text, block: text.includes('\n') || text.length > 72 };
  });
}

/** Text cut to about `lines` lines and `chars` characters, and how much was left out. */
export function clip(text: string, lines = 24, chars = 2400): { text: string; more: number } {
  let cut = text.length > chars ? text.slice(0, chars) : text;
  const rows = cut.split('\n');
  if (rows.length > lines) cut = rows.slice(0, lines).join('\n');
  return { text: cut, more: text.length - cut.length };
}

/** A tool's result as it reads best: JSON laid out, anything else as it is. */
export function prettyResult(content: string): string {
  const t = content.trim();
  if (!/^[[{]/.test(t)) return content;
  try {
    return JSON.stringify(JSON.parse(t), null, 2);
  } catch {
    return content;
  }
}
