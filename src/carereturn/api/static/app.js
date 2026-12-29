import { parseCsv, readText, toCsv } from "./csv.js";
import {
  acceptedValues, EXAMPLE_STAY, EXCLUDED_DISCHARGE_CODES, FIELD_BY_NAME, FIELDS,
  KNOWN_SPECIALTIES, MAX_BATCH_SIZE, parseField, QUESTIONS, REQUIRED_FIELDS, SECTIONS, valueLabel,
} from "./fields.js";

const MAX_ROWS = 10000; // Keeps the page responsive; sent in requests of MAX_BATCH_SIZE.
const PAGE_SIZE = 100;
const DEFAULT_CAPACITY = 0.2; // Follow-up budget assumed by the project (params.yaml).
const NEAR_THRESHOLD = 0.02;
const EVALUATED_VERSION = "3"; // Version measured in reports/test_metrics.json.
const ID_COLUMNS = ["dossier", "encounter_id", "patient_nbr", "id"];

const $ = (id) => document.getElementById(id);

/** Create an element. Text always goes through text nodes, never through HTML. */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key.startsWith("--")) node.style.setProperty(key, value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined));
  return node;
}

const number = new Intl.NumberFormat("fr-FR");
const plural = (n, one, many) => `${number.format(n)} ${n > 1 ? many : one}`;
const percent = (value, digits = 1) => new Intl.NumberFormat("fr-FR", {
  style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits,
}).format(value);
/** One decimal, or more when rounding would hide which side of the threshold a score is on. */
function scoreText(score, threshold) {
  let digits = 1;
  while (digits < 4 && score !== threshold && percent(score, digits) === percent(threshold, digits)) {
    digits += 1;
  }
  return percent(score, digits);
}

function scale(score, threshold) {
  return el("div", { class: "scale", "aria-hidden": "true", "--v": `${score * 100}%`, "--t": `${threshold * 100}%` },
    el("i"), el("b"));
}

/* ---------- API ---------- */

class ApiError extends Error {
  constructor(title, message, { items = [], errors = [], retry = false } = {}) {
    super(message);
    Object.assign(this, { title, items, errors, retry });
  }
}

async function request(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: body ? "POST" : "GET",
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body && JSON.stringify(body),
      cache: "no-store",
      signal: AbortSignal.timeout(60000),
    });
  } catch {
    throw new ApiError("Service injoignable.", "Vérifiez que CareReturn est démarré et que votre connexion fonctionne, puis réessayez.", { retry: true });
  }
  const data = await response.json().catch(() => null);
  if (response.ok && data) return data;
  if (response.status === 503) {
    throw new ApiError("Modèle indisponible.", "Le service répond, mais aucun modèle n’est chargé. Prévenez la personne qui administre CareReturn, puis réessayez.", { retry: true });
  }
  if (response.status === 422) {
    const errors = Array.isArray(data?.detail) ? data.detail : [];
    throw new ApiError("Des valeurs ont été refusées par le service.", "Corrigez les champs indiqués, puis relancez le calcul.", { errors });
  }
  throw new ApiError("Le calcul n’a pas abouti.", `Le service a renvoyé une erreur (code ${response.status}). Réessayez dans un instant.`, { retry: true });
}

function showAlert(box, error, retry) {
  box.replaceChildren(
    el("p", {}, el("strong", {}, error.title), " ", error.message),
    ...(error.items?.length ? [el("ul", {}, error.items.map((item) => el("li", {}, item)))] : []),
    ...(error.retry && retry ? [el("button", { type: "button", class: "button quiet", onclick: retry }, "Réessayer")] : []),
  );
  box.hidden = false;
}

/* ---------- Service status ---------- */

const service = { state: "wait", version: null, last: null };

function renderService() {
  const texts = {
    wait: "Vérification du service",
    ok: `Service disponible, modèle v${service.version}`,
    model: "Modèle indisponible",
    offline: "Service injoignable",
  };
  $("status").dataset.state = { model: "down", offline: "down" }[service.state] ?? service.state;
  $("status-text").textContent = texts[service.state];
  const later = "affiché après un premier calcul";
  const facts = [
    ["Service", { wait: "vérification en cours", offline: "injoignable" }[service.state] ?? "répond"],
    ["Modèle", { ok: "chargé", model: "non chargé" }[service.state] ?? "inconnu"],
    ["Version", service.version ?? "inconnue"],
    ["Nom", service.last?.model_name ?? later],
    ["Seuil de signalement", service.last ? percent(service.last.threshold) : later],
  ];
  $("service-facts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
  $("perf-version").textContent = "Modèle version 3, évalué sur 19 870 séjours de test. Les deux objectifs du projet ne sont pas atteints."
    + (service.version && service.version !== EVALUATED_VERSION
      ? ` La version servie est la ${service.version} : ces mesures ne la décrivent pas.` : "");
}

async function checkHealth() {
  try {
    const health = await request("health");
    Object.assign(service, { state: "ok", version: health.model_version });
  } catch (error) {
    Object.assign(service, { state: error.title.startsWith("Modèle") ? "model" : "offline", version: null });
  }
  renderService();
}

function remember(prediction) {
  Object.assign(service, { state: "ok", version: prediction.model_version, last: prediction });
  renderService();
}

/* ---------- Navigation ---------- */

const VIEWS = { liste: "Classer une liste", sejour: "Un seul séjour", modele: "Modèle et limites" };

function route(moveFocus = true) {
  const hash = location.hash.slice(1);
  if (hash && !VIEWS[hash]) return; // e.g. the skip link
  const current = hash || "liste";
  for (const view of Object.keys(VIEWS)) $(`view-${view}`).hidden = view !== current;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${current}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = `${VIEWS[current]} · CareReturn`;
  if (moveFocus) {
    window.scrollTo(0, 0);
    $(`h-${current}`).focus({ preventScroll: true });
  }
}

/* ---------- Form ---------- */

const form = $("form");

function optionNodes(field) {
  const make = ([value, label]) =>
    el("option", { value }, field.type === "code" ? `${label} (${value})` : label);
  return field.groups
    ? Object.entries(field.groups).map(([label, options]) => el("optgroup", { label }, options.map(make)))
    : field.options.map(make);
}

function fieldNode(field) {
  const id = `f-${field.name}`;
  const error = el("span", { class: "error", id: `${id}-error`, hidden: true });
  if (field.segmented) {
    return el("fieldset", { class: "field wide", id: `${id}-box`, "aria-describedby": `${id}-error` },
      el("legend", {}, field.label),
      el("div", { class: "segments" }, field.options.map(([value, label], index) =>
        el("label", {}, el("input", { type: "radio", name: field.name, value, id: index ? undefined : id }), field.chip?.(value) ?? label))),
      error);
  }
  const described = [field.hint && `${id}-hint`, `${id}-error`].filter(Boolean).join(" ");
  const common = { id, name: field.name, "aria-describedby": described, "aria-required": field.required && "true" };
  let control;
  if (field.options) {
    control = el("select", common, el("option", { value: "" }, field.required ? "Choisir" : "Non renseigné"), optionNodes(field));
  } else if (field.type === "icd9") {
    control = el("input", { ...common, type: "text", autocomplete: "off", spellcheck: "false", maxlength: 7 });
  } else {
    control = el("input", {
      ...common, type: "number", min: field.formMin ?? field.min, max: field.max,
      step: field.type === "float" ? "any" : 1, inputmode: field.type === "float" ? "decimal" : "numeric",
    });
  }
  return el("div", { class: field.wide ? "field wide" : "field", id: `${id}-box` },
    el("label", { for: id }, field.short ?? field.label),
    field.unit ? el("div", { class: "unit" }, control, el("span", {}, field.unit)) : control,
    field.hint ? el("span", { class: "hint", id: `${id}-hint` }, field.hint) : null,
    error);
}

const QUESTION_OF = new Map(QUESTIONS.flatMap((q) => q.fields.map((name) => [name, q])));
const boxOf = (name) => $(`f-${name}-box`);
const answerOf = (question) => form.elements[`q-${question.id}`]?.value ?? "";

/** One line of the sheet: the question on the left, its answers on the right. */
function questionNode(question) {
  const { id, label, hint, presets, other } = question;
  const fields = question.fields.map((name) => fieldNode(FIELD_BY_NAME.get(name)));
  const title = [label, hint ? el("small", {}, hint) : null];
  if (!presets) {
    if (!question.numbers) return el("div", { class: "q solo", id: `q-${id}` }, el("span", { class: "q-title", "aria-hidden": "true" }, title), el("div", {}, fields));
    return el("fieldset", { class: "q", id: `q-${id}` }, el("legend", { class: "sr" }, label),
      el("span", { class: "q-title" }, title), el("div", { class: "numbers" }, fields));
  }
  const options = [...presets.map(([text], i) => [String(i), text]), ["other", other]];
  return el("fieldset", { class: "q", id: `q-${id}`, "aria-describedby": `q-${id}-error` },
    el("legend", { class: "sr" }, label),
    el("span", { class: "q-title" }, title),
    el("div", {},
      el("div", { class: "segments" }, options.map(([value, text]) =>
        el("label", {}, el("input", { type: "radio", name: `q-${id}`, value }), text))),
      el("p", { class: "recap", id: `q-${id}-recap`, hidden: true }),
      el("div", { class: "grid detail", id: `q-${id}-detail`, hidden: true }, fields,
        question.fillZero ? el("button", { type: "button", class: "link", id: `q-${id}-zero`, onclick: () => {
          for (const name of question.fields) if (isBlank(name)) form.elements[name].value = "0";
          formChanged();
          form.elements[question.fields[0]].focus();
        } }, "Mettre 0 dans les cases vides") : null),
      el("span", { class: "error", id: `q-${id}-error`, hidden: true })));
}

const isBlank = (name) => form.elements[name].value === "" && !form.elements[name].validity?.badInput;

/** Set a control. Radio groups ignore "" unless a choice has that value: uncheck them. */
function setControl(name, value) {
  const control = form.elements[name];
  if (value === "" && control instanceof RadioNodeList) for (const radio of control) radio.checked = false;
  else control.value = value;
}

/** Apply the answer the user just picked to the fields it states. */
function applyPreset(question) {
  const answer = answerOf(question);
  if (answer === "other" && !question.clearOnOther) return; // Keep the values, now editable.
  const values = answer === "other" ? {} : question.presets[answer][1];
  for (const name of question.fields) setControl(name, String(values[name] ?? ""));
}

/** Pick the answer matching values loaded from an example or a list. */
function matchPreset(question) {
  const value = (name) => form.elements[name].value;
  const index = question.presets.findIndex(([, values]) =>
    Object.entries(values).every(([name, v]) => value(name) === String(v)));
  const filled = question.fields.some((name) => value(name) !== "");
  setControl(`q-${question.id}`, index >= 0 ? String(index) : filled ? "other" : "");
}

/** Show the fields a preset leaves open, and spell out the ones it states. */
function syncQuestion(question) {
  const answer = answerOf(question);
  const stated = answer === "" ? null : answer === "other" ? {} : question.presets[answer][1];
  for (const name of question.fields) boxOf(name).hidden = !stated || name in stated;
  $(`q-${question.id}-detail`).hidden = !stated || question.fields.every((name) => name in stated);
  if (question.fillZero) $(`q-${question.id}-zero`).hidden = !question.fields.some(isBlank);
  const recap = $(`q-${question.id}-recap`);
  const names = Object.keys(stated ?? {});
  recap.hidden = !names.length;
  recap.textContent = names.map((name) => {
    const field = FIELD_BY_NAME.get(name);
    const raw = form.elements[name].value;
    const text = valueLabel(name, raw);
    return `${field.label}\u00a0: ${text.charAt(0).toLowerCase()}${text.slice(1)}${field.type === "code" ? ` (${raw})` : ""}`;
  }).join(" · ");
}

function buildForm() {
  const nodes = [el("div", { class: "sheet" }, QUESTIONS.map(questionNode)),
    el("div", { class: "optional-title" }, el("h2", {}, "Affiner le score"),
      el("p", {}, "Facultatif. Sans ces informations, le modèle est plus faible et signale davantage de séjours. Laissez vide ce que vous ne savez pas."))];
  for (const section of SECTIONS.filter((s) => s.optional)) {
    const grid = el("div", { class: "grid" }, section.fields.map(fieldNode));
    const body = el("div", {});
    if (section.id === "historique") {
      grid.id = "history-grid";
      grid.hidden = true;
      body.append(el("fieldset", { class: "field" },
        el("legend", {}, "Le patient a-t-il déjà été hospitalisé avant ce séjour ?"),
        el("div", { class: "segments" }, [["", "Je ne sais pas"], ["none", "Non, jamais"], ["some", "Oui"]].map(([value, label]) =>
          el("label", {}, el("input", { type: "radio", name: "history", value, checked: value === "" }), label)))));
    }
    if (section.id === "medicaments") {
      body.append(el("p", { class: "fill-meds" }, "Indiquez les molécules prescrites, puis ",
        el("button", { type: "button", class: "link", onclick: () => {
          for (const field of section.fields) if (!form.elements[field.name].value) form.elements[field.name].value = "No";
          formChanged();
        } }, "marquer toutes les autres comme non prescrites")));
    }
    body.append(grid);
    nodes.push(el("details", { class: "section", id: `d-${section.id}` },
      el("summary", {}, el("h2", {}, section.title), el("small", { id: `c-${section.id}` })), body));
  }
  $("form-sections").replaceChildren(...nodes);
}

const isHistory = (field) => field.name.startsWith("prior_") || field.name.startsWith("prev_");

function setError(field, message) {
  const box = $(`f-${field.name}-box`);
  const slot = $(`f-${field.name}-error`);
  slot.textContent = message ?? "";
  slot.hidden = !message;
  box.classList.toggle("bad", Boolean(message));
  const control = $(`f-${field.name}`);
  if (message) control.setAttribute("aria-invalid", "true");
  else control.removeAttribute("aria-invalid");
}

/** Read the form: {stay, errors: [[field, message]]}. Unknown fields are left out. */
function readForm() {
  const stay = {};
  const errors = [];
  const history = form.elements.history.value;
  for (const field of FIELDS) {
    if (isHistory(field) && history !== "some") continue;
    const control = form.elements[field.name];
    // A number input reports "" for text it cannot read: do not treat that as unknown.
    const unreadable = control.validity?.badInput;
    let { value, error } = unreadable ? { error: "nombre attendu" } : parseField(field, control.value);
    if (!error && value < field.formMin) error = `doit être entre ${field.formMin} et ${field.max}`;
    if (error) errors.push([field, error]);
    else if (value !== undefined) stay[field.name] = value;
  }
  if (history === "some") {
    const total = stay.prior_encounters;
    if (total === undefined && !errors.some(([f]) => f.name === "prior_encounters")) {
      errors.push([FIELD_BY_NAME.get("prior_encounters"), "à renseigner, ou choisir « Je ne sais pas »"]);
    }
    if (total !== undefined && stay.prior_emergency_admissions > total) {
      errors.push([FIELD_BY_NAME.get("prior_emergency_admissions"), "dépasse le nombre de séjours antérieurs"]);
    }
  }
  if (history === "none") {
    // No earlier stay implies no earlier emergency stay, as in the training data.
    stay.prior_encounters = 0;
    stay.prior_emergency_admissions = 0;
  }
  return { stay, errors };
}

/** What a collapsed optional section currently holds. */
function sectionSummary({ id, fields }) {
  const history = form.elements.history.value;
  if (id === "historique" && history !== "some") return history === "none" ? "aucun séjour antérieur" : "";
  const filled = fields.filter((f) => form.elements[f.name].value !== "");
  if (id === "historique") return `${filled.length} sur ${fields.length} renseignés`;
  const absent = id === "medicaments" ? filled.filter((f) => form.elements[f.name].value === "No") : [];
  const parts = filled.filter((f) => !absent.includes(f)).map((f) => {
    const text = valueLabel(f.name, form.elements[f.name].value);
    return id === "medicaments" ? `${f.label}, ${text.toLowerCase()}` : text;
  });
  if (absent.length) parts.push(plural(absent.length, "molécule non prescrite", "molécules non prescrites"));
  return parts.join(" ; ");
}

/** Answers still expected: one per question, one per number. */
function progress() {
  const invalid = new Set(readForm().errors.map(([field]) => field.name));
  const items = QUESTIONS.flatMap((q) => (q.numbers
    ? q.fields.map((name) => ({ label: FIELD_BY_NAME.get(name).label, done: !invalid.has(name), target: () => $(`f-${name}`) }))
    : [{ label: q.label, done: !q.fields.some((name) => invalid.has(name)), target: () => questionTarget(q) }]));
  return { total: items.length, missing: items.filter((item) => !item.done) };
}

/** First control of a question that still needs the user. */
function questionTarget(question) {
  const open = question.fields.find((name) => !boxOf(name).hidden && (parseField(FIELD_BY_NAME.get(name), form.elements[name].value).error));
  return open ? $(`f-${open}`) : document.querySelector(`#q-${question.id} input`);
}

function syncForm() {
  $("history-grid").hidden = form.elements.history.value !== "some";
  QUESTIONS.filter((q) => q.presets).forEach(syncQuestion);
  for (const section of SECTIONS.filter((s) => s.optional)) $(`c-${section.id}`).textContent = sectionSummary(section);
  const { total, missing } = progress();
  $("form-left").textContent = missing.length ? `Encore ${plural(missing.length, "réponse", "réponses")}` : "Prêt pour le calcul";
  if (!$("result").classList.contains("filled")) renderTodo(total, missing);
}

function renderTodo(total, missing) {
  $("result").replaceChildren(
    el("h2", {}, "Risque de réadmission à 30 jours"),
    el("progress", { max: total, value: total - missing.length, "aria-label": "Réponses données" }),
    el("p", {}, `${plural(total - missing.length, "réponse", "réponses")} sur ${total}`),
    missing.length
      ? el("ul", { class: "todo" }, missing.map(({ label, target }) => el("li", {},
        el("button", { type: "button", class: "link", onclick: () => target().focus() }, label))))
      : el("p", { class: "empty" }, "Tout est prêt. Lancez le calcul pour voir le score."));
}

let scoreRun = 0;
let submitted = false;

function formChanged() {
  scoreRun += 1; // An answer still on its way no longer matches the form.
  syncForm();
  setBusy(false);
  const result = $("result");
  if (result.classList.contains("filled") && !result.classList.contains("is-stale")) {
    result.classList.add("is-stale");
    result.prepend(el("p", { class: "stale" }, "Le formulaire a changé. Relancez le calcul."));
  }
}

function setBusy(busy) {
  $("form-submit").disabled = busy;
  $("form-submit").textContent = busy ? "Calcul en cours" : "Calculer le risque";
}

function clearFormErrors() {
  FIELDS.forEach((field) => setError(field));
  for (const question of QUESTIONS.filter((q) => q.presets)) setQuestionError(question);
  $("form-error").hidden = true;
}

function setQuestionError(question, message) {
  const slot = $(`q-${question.id}-error`);
  slot.textContent = message ?? "";
  slot.hidden = !message;
  $(`q-${question.id}`).classList.toggle("bad", Boolean(message));
}

function resetResult() {
  $("result").classList.remove("filled", "is-stale");
  syncForm();
}

function fillForm(stay, origin) {
  form.reset();
  clearFormErrors();
  submitted = false;
  for (const [name, value] of Object.entries(stay)) {
    const control = form.elements[name];
    if (!control) continue;
    const text = String(value);
    // An imported value may be missing from the usual choices: keep it as is.
    if (control.tagName === "SELECT" && ![...control.options].some((o) => o.value === text)) {
      control.append(el("option", { value: text }, text));
    }
    control.value = text;
  }
  const hasHistory = FIELDS.some((f) => isHistory(f) && stay[f.name] !== undefined);
  form.elements.history.value = stay.prior_encounters === 0 ? "none" : hasHistory ? "some" : "";
  QUESTIONS.filter((q) => q.presets).forEach(matchPreset);
  $("form-origin").textContent = origin;
  formChanged();
  resetResult();
}

/** Mark errors where the user can fix them: on the field, or on its question. */
function showFormErrors(errors, moveFocus = true) {
  clearFormErrors();
  const items = new Map();
  const order = [...QUESTION_OF.keys()];
  const rank = ([field]) => (order.includes(field.name) ? order.indexOf(field.name) : order.length);
  for (const [field, message] of [...errors].sort((a, b) => rank(a) - rank(b))) {
    const question = QUESTION_OF.get(field.name);
    if (question?.presets && boxOf(field.name).hidden) {
      setQuestionError(question, "choisissez une réponse");
      items.set(question.id, [question.label, "choisissez une réponse", () => questionTarget(question)]);
    } else {
      setError(field, message);
      if (moveFocus) $(`f-${field.name}`).closest("details")?.setAttribute("open", "");
      items.set(field.name, [field.label, message, () => $(`f-${field.name}`)]);
    }
  }
  if (!items.size) return;
  const box = $("form-error");
  box.replaceChildren(
    el("p", {}, el("strong", {}, `${plural(items.size, "réponse est à compléter ou corriger", "réponses sont à compléter ou corriger")}.`)),
    el("ul", {}, [...items.values()].map(([label, message, target]) => el("li", {},
      el("button", { type: "button", class: "link", onclick: () => {
        target().closest("details")?.setAttribute("open", "");
        target().focus();
      } }, label), ` : ${message}`))));
  box.hidden = false;
  if (moveFocus) {
    box.focus({ preventScroll: true });
    box.scrollIntoView({ block: "start" });
  }
}

function renderScore(prediction, stay) {
  const { risk_score: score, threshold, flagged } = prediction;
  const text = scoreText(score, threshold);
  const measured = prediction.model_version === EVALUATED_VERSION;
  const optionalCount = FIELDS.filter((f) => !f.required && stay[f.name] !== undefined).length;
  const optionalTotal = FIELDS.length - REQUIRED_FIELDS.length;
  const notes = [];
  if (Math.abs(score - threshold) < NEAR_THRESHOLD) {
    notes.push("Score à moins de 2 points du seuil : le classement signalé ou non signalé tient ici à peu de chose.");
  }
  if (optionalCount === 0) {
    notes.push("Aucun champ facultatif n’est renseigné : ce score est moins fiable, et le modèle signale davantage de séjours dans ce cas.");
  } else if (optionalCount < optionalTotal) {
    notes.push(`${optionalCount} champs facultatifs sur ${optionalTotal} pris en compte.`);
  }
  const result = $("result");
  $("announce").textContent = `Risque de réadmission à 30 jours : ${text}. ${flagged ? "Signalé" : "Non signalé"}.`;
  result.classList.remove("is-stale");
  result.classList.add("filled", "fresh");
  result.replaceChildren(
    el("h2", {}, "Risque de réadmission à 30 jours"),
    el("p", { class: "big" }, text),
    scale(score, threshold),
    el("p", { class: "ends" }, el("span", {}, "0 %"), el("span", {}, `Seuil de signalement : ${percent(threshold)}`), el("span", {}, "100 %")),
    el("p", { class: "verdict" }, el("span", flagged ? { class: "marked", "--i": 0 } : {}, flagged ? "Signalé" : "Non signalé")),
    el("p", {}, flagged
      ? "Le score atteint le seuil : le modèle propose d’examiner ce dossier en priorité."
      : "Le score est sous le seuil. Cela ne veut pas dire que le patient est sans risque."),
    measured ? el("p", {}, flagged
      ? "Sur les données de test, 877 des 3 958 séjours signalés ont été suivis d’une réadmission."
      : "Sur les données de test, 1 386 des 2 263 réadmissions concernaient des séjours non signalés.") : "",
    ...notes.map((note) => el("p", { class: "aside" }, note)),
    el("dl", { class: "facts aside" },
      el("dt", {}, "Modèle"), el("dd", {}, prediction.model_name),
      el("dt", {}, "Version"), el("dd", {}, prediction.model_version)),
  );
  if (matchMedia("(max-width: 62rem)").matches) {
    result.focus({ preventScroll: true });
    result.scrollIntoView({ block: "start" });
  }
}

async function submitForm(event) {
  event?.preventDefault();
  submitted = true;
  const { stay, errors } = readForm();
  if (errors.length) return showFormErrors(errors);
  clearFormErrors();
  scoreRun += 1;
  const run = scoreRun;
  setBusy(true);
  try {
    const prediction = await request("predict", stay);
    if (run !== scoreRun) return undefined;
    remember(prediction);
    renderScore(prediction, stay);
  } catch (error) {
    if (run !== scoreRun) return undefined;
    if (!(error instanceof ApiError)) throw error;
    const refused = error.errors
      .map((item) => FIELD_BY_NAME.get(item.loc?.[1]))
      .filter(Boolean)
      .map((field) => [field, `valeur refusée, attendu : ${acceptedValues(field)}`]);
    if (refused.length) {
      for (const [field] of refused) { // Show the refused field itself, not only its shortcut.
        const question = QUESTION_OF.get(field.name);
        if (question?.presets) form.elements[`q-${question.id}`].value = "other";
      }
      syncForm();
      showFormErrors(refused);
    }
    else {
      showAlert($("form-error"), error, submitForm);
      $("form-error").scrollIntoView({ block: "center" });
      checkHealth();
    }
    // An older score must not be read as the answer to this request.
    resetResult();
  } finally {
    if (run === scoreRun) setBusy(false);
  }
  return undefined;
}

/* ---------- Batch ---------- */

let batchRun = 0;
let batch = null;

/** Turn CSV text into scorable stays, set-aside lines and column notes. */
function readStays(text) {
  const [header, ...rows] = parseCsv(text);
  if (!header) throw new ApiError("Ce fichier est vide.", "Il faut une ligne d’en-têtes, puis une ligne par séjour.");
  const canonical = new Map([...FIELDS.map((f) => f.name), ...ID_COLUMNS].map((name) => [name.toLowerCase(), name]));
  const columns = header.cells.map((cell) => canonical.get(cell.trim().toLowerCase()) ?? cell.trim());
  const repeated = columns.filter((name, i) => canonical.has(name.toLowerCase()) && columns.indexOf(name) !== i);
  if (repeated.length) {
    throw new ApiError("Des colonnes sont en double.", "Gardez une seule colonne de chaque :", { items: [...new Set(repeated)] });
  }
  const missing = REQUIRED_FIELDS.filter((field) => !columns.includes(field.name));
  if (missing.length) {
    throw new ApiError(`${plural(missing.length, "colonne obligatoire manque", "colonnes obligatoires manquent")}.`,
      "Les noms de colonnes doivent être ceux du fichier d’exemple :", { items: missing.map((f) => `${f.name} (${f.label})`) });
  }
  if (!rows.length) throw new ApiError("Aucun séjour dans ce fichier.", "Il contient des en-têtes, mais aucune ligne de données.");
  if (rows.length > MAX_ROWS) {
    throw new ApiError("Fichier trop long.", `Il contient ${number.format(rows.length)} séjours, pour ${number.format(MAX_ROWS)} au maximum. Découpez-le en plusieurs fichiers.`);
  }

  const idColumn = ID_COLUMNS.find((name) => columns.includes(name));
  const stays = [];
  const aside = [];
  const unknownSpecialties = new Set();
  for (const { line, cells } of rows) {
    const id = (idColumn && cells[columns.indexOf(idColumn)]?.trim()) || "";
    if (cells.length !== columns.length) {
      aside.push({ line, id, reason: `${cells.length} cellules au lieu de ${columns.length}` });
      continue;
    }
    const stay = {};
    const problems = [];
    for (const field of FIELDS) {
      const index = columns.indexOf(field.name);
      if (index < 0) continue;
      const { value, error } = parseField(field, cells[index]);
      if (error) problems.push(`${field.name}, ${error}`);
      else if (value !== undefined) stay[field.name] = value;
    }
    if (EXCLUDED_DISCHARGE_CODES.has(String(stay.discharge_disposition_id))) {
      aside.push({ line, id, reason: "sortie par décès ou en soins palliatifs, hors du périmètre du modèle" });
    } else if (problems.length) {
      aside.push({ line, id, reason: problems.join(" ; ") });
    } else {
      if (stay.medical_specialty && !KNOWN_SPECIALTIES.has(stay.medical_specialty)) unknownSpecialties.add(stay.medical_specialty);
      stays.push({ line, id, stay });
    }
  }
  const ignored = columns.filter((name) => !FIELD_BY_NAME.has(name) && name !== idColumn).map((name) => name || "(sans nom)");
  const withoutOptional = stays.filter(({ stay }) => Object.keys(stay).length === REQUIRED_FIELDS.length).length;
  return { stays, aside, ignored, withoutOptional, unknownSpecialties: [...unknownSpecialties] };
}

function batchError(error, retry) {
  $("batch-progress").textContent = "";
  $("batch-result").hidden = true;
  batch = null;
  showAlert($("batch-error"), error, retry);
  $("batch-error").scrollIntoView({ block: "nearest" });
}

async function scoreFile(file) {
  batchRun += 1;
  const run = batchRun;
  const retry = () => scoreFile(file);
  $("batch-error").hidden = true;
  $("batch-result").hidden = true;
  $("batch-progress").textContent = "Lecture du fichier";
  try {
    const text = await readText(file);
    if (run !== batchRun) return;
    const parsed = readStays(text);
    if (!parsed.stays.length) {
      throw new ApiError("Aucune ligne ne peut être classée.", "Corrigez le fichier, puis importez-le à nouveau.", {
        items: listAside(parsed.aside),
      });
    }
    const scored = [];
    for (let start = 0; start < parsed.stays.length; start += MAX_BATCH_SIZE) {
      $("batch-progress").textContent = `Calcul des scores : ${number.format(start)} sur ${number.format(parsed.stays.length)}`;
      const part = parsed.stays.slice(start, start + MAX_BATCH_SIZE);
      let answer;
      try {
        answer = await request("predict/batch", { encounters: part.map(({ stay }) => stay) });
      } catch (error) {
        if (error.errors?.length) {
          error.items = error.errors.slice(0, 20).map(({ loc = [] }) =>
            `Ligne ${part[loc[2]]?.line ?? "inconnue"} : ${loc[3] ?? "séjour"}`);
          error.message = "Corrigez ces valeurs dans le fichier, puis importez-le à nouveau.";
        }
        throw error;
      }
      if (run !== batchRun) return;
      if (answer.predictions.length !== part.length) {
        throw new ApiError("Réponse incomplète.", "Le service n’a pas renvoyé un score par séjour.", { retry: true });
      }
      part.forEach((item, i) => scored.push({ ...item, prediction: answer.predictions[i] }));
    }
    const versions = new Set(scored.map(({ prediction: p }) => `${p.model_version}/${p.threshold}`));
    if (versions.size > 1) {
      throw new ApiError("Le modèle a changé pendant le calcul.", "Les scores ne sont pas comparables entre eux. Relancez le classement.", { retry: true });
    }
    scored.sort((a, b) => b.prediction.risk_score - a.prediction.risk_score || a.line - b.line);
    batch = {
      ...parsed, rows: scored, fileName: file.name, shown: PAGE_SIZE,
      capacity: Math.ceil(scored.length * DEFAULT_CAPACITY),
    };
    remember(scored[0].prediction);
    $("batch-progress").textContent = "";
    $("upload").classList.add("done");
    $("file-label").textContent = "Changer de fichier";
    renderBatch();
  } catch (error) {
    if (run !== batchRun) return;
    if (error instanceof ApiError) {
      batchError(error, retry);
      if (error.retry) checkHealth();
    } else {
      batchError(new ApiError("Fichier illisible.", error.message));
    }
  }
}

function listAside(aside) {
  const items = aside.slice(0, 50).map(({ line, id, reason }) => `Ligne ${line}${id ? ` (${id})` : ""} : ${reason}`);
  if (aside.length > 50) items.push(`et ${number.format(aside.length - 50)} autres, listées dans l’export CSV`);
  return items;
}

function batchNotes() {
  const { aside, ignored, withoutOptional, unknownSpecialties, rows } = batch;
  const notes = [];
  if (aside.length) {
    notes.push(el("details", { class: "warn", open: aside.length <= 5 },
      el("summary", {}, `${plural(aside.length, "séjour non classé, à examiner à part", "séjours non classés, à examiner à part")}`),
      el("ul", { tabindex: aside.length > 5 ? 0 : undefined }, listAside(aside).map((item) => el("li", {}, item)))));
  }
  const texts = [];
  if (withoutOptional) {
    const who = withoutOptional === rows.length ? "Aucun séjour n’a de" : `${plural(withoutOptional, "séjour n’a", "séjours n’ont")} aucun`;
    texts.push(`${who} champ facultatif renseigné : le score est alors moins fiable, et le modèle signale davantage de séjours.`);
  }
  if (ignored.length) texts.push(`Colonnes ignorées, non envoyées au service : ${ignored.join(", ")}. Vérifiez qu’il ne s’agit pas d’une faute de frappe.`);
  if (unknownSpecialties.length) texts.push(`Spécialités inconnues du modèle, sans effet utile sur le score : ${unknownSpecialties.slice(0, 8).join(", ")}.`);
  if (texts.length) notes.push(el("div", { class: "warn" }, texts.map((text) => el("p", {}, text))));
  return notes;
}

function capacityText() {
  const { rows, capacity } = batch;
  const flagged = rows.filter((row) => row.prediction.flagged).length;
  const base = `${plural(flagged, "signalé", "signalés")} : score au moins égal au seuil de ${percent(rows[0].prediction.threshold)}.`;
  if (!capacity) return base;
  const left = flagged - capacity;
  if (left > 0) return `${base} Avec ${plural(capacity, "dossier examiné", "dossiers examinés")}, ${plural(left, "signalé reste", "signalés restent")} de côté.`;
  return `${base} Votre capacité permet de tous les examiner.`;
}

function batchRow(row, index) {
  const { prediction, stay, line, id } = row;
  const age = valueLabel("age", stay.age);
  const flagged = prediction.flagged;
  const name = id || `Ligne ${line}`;
  return el("tr", { class: batch.capacity && index >= batch.capacity ? "beyond" : undefined, "--i": index },
    el("td", { class: "rank" }, String(index + 1)),
    el("th", { scope: "row", class: "id" },
      el("button", { type: "button", class: "link", "aria-label": `Ouvrir le séjour ${name}`, onclick: () => {
        fillForm(stay, `Séjour ${name}, importé de ${batch.fileName}.`);
        location.hash = "sejour";
        submitForm();
      } }, el("span", { class: flagged ? "marked" : undefined }, name)),
      el("span", { class: "brief" }, `${age}, séjour de ${stay.time_in_hospital}\u00a0j, ${stay.number_inpatient}\u00a0hosp. dans l’année`)),
    el("td", { class: "risk" },
      el("div", { class: "risk-row" },
        el("span", { class: "pct" }, scoreText(prediction.risk_score, prediction.threshold)),
        scale(prediction.risk_score, prediction.threshold)),
      el("span", { class: `brief state ${flagged ? "on" : "off"}` }, flagged ? "Signalé" : "Non signalé")),
    el("td", { class: `state-col state ${flagged ? "on" : "off"}` }, flagged ? "Signalé" : "Non signalé"),
    el("td", { class: "fact" }, age),
    el("td", { class: "fact" }, `${stay.time_in_hospital} j`),
    el("td", { class: "fact" }, String(stay.number_inpatient)));
}

function drawRows() {
  const { rows, capacity, shown } = batch;
  const nodes = rows.slice(0, shown).map(batchRow);
  if (capacity > 0 && capacity < rows.length && capacity <= nodes.length) {
    nodes.splice(capacity, 0, el("tr", { class: "cut" },
      el("td", { colspan: 7 }, `Limite de votre capacité : ${plural(capacity, "dossier", "dossiers")}`)));
  }
  $("batch-rows").replaceChildren(...nodes);
  $("batch-summary").textContent = capacityText();
  $("batch-more").hidden = shown >= rows.length;
  $("batch-more").textContent = `Afficher la suite (${number.format(Math.max(rows.length - shown, 0))} séjours)`;
}

function renderBatch() {
  const { rows, capacity } = batch;
  const table = el("table", { class: "list fresh" },
    el("caption", { class: "sr" }, "Séjours classés par risque décroissant"),
    el("thead", {}, el("tr", {},
      el("th", { scope: "col", class: "rank" }, "Rang"),
      el("th", { scope: "col" }, "Dossier"),
      el("th", { scope: "col", class: "risk" }, "Risque à 30 jours"),
      el("th", { scope: "col", class: "state-col" }, "Statut"),
      el("th", { scope: "col", class: "fact" }, "Âge"),
      el("th", { scope: "col", class: "fact" }, "Durée"),
      el("th", { scope: "col", class: "fact" }, "Hospitalisations dans l’année"))),
    el("tbody", { id: "batch-rows" }));
  const input = el("input", { type: "number", id: "capacity", min: 0, max: rows.length, step: 1, value: capacity, inputmode: "numeric", "aria-describedby": "batch-summary" });
  input.addEventListener("input", () => {
    batch.capacity = Math.min(Math.max(Math.floor(Number(input.value)) || 0, 0), rows.length);
    table.classList.remove("fresh");
    drawRows();
  });
  $("batch-result").replaceChildren(
    el("div", { class: "summary" },
      el("div", {},
        el("h2", { id: "batch-title", tabindex: "-1" }, plural(rows.length, "séjour classé", "séjours classés")),
        el("p", { id: "batch-summary", "aria-live": "polite" }),
        el("p", {}, `Un séjour non signalé n’est pas sans risque. Fichier : ${batch.fileName}. Modèle version ${rows[0].prediction.model_version}.`)),
      el("div", { class: "tools" },
        el("div", { class: "capacity" }, el("label", { for: "capacity" }, "Dossiers que vous pouvez examiner"), input),
        el("button", { type: "button", class: "button", onclick: exportBatch }, "Exporter en CSV"))),
    ...batchNotes(),
    table,
    el("button", { type: "button", class: "button quiet more", id: "batch-more", onclick: () => {
      batch.shown += PAGE_SIZE;
      table.classList.remove("fresh");
      drawRows();
    } }));
  $("batch-result").hidden = false;
  drawRows();
  $("batch-title").focus({ preventScroll: true });
}

function exportBatch() {
  const { rows, aside, capacity } = batch;
  const names = FIELDS.map((field) => field.name);
  const decimal = (value, digits) => value.toFixed(digits).replace(".", ",");
  const lines = [["rang", "dossier", "ligne_fichier", "risque_30j_pct", "seuil_pct", "signale", "dans_la_capacite", "modele", "version_modele", "remarque", ...names]];
  rows.forEach(({ prediction: p, stay, id, line }, i) => lines.push([
    i + 1, id, line, decimal(p.risk_score * 100, 2), decimal(p.threshold * 100, 2), p.flagged ? "oui" : "non",
    capacity ? (i < capacity ? "oui" : "non") : "", p.model_name, p.model_version, "",
    ...names.map((name) => (typeof stay[name] === "number" ? String(stay[name]).replace(".", ",") : stay[name])),
  ]));
  for (const { line, id, reason } of aside) {
    lines.push(["", id, line, "", "", "", "", "", "", `Non classé : ${reason}`, ...names.map(() => "")]);
  }
  const url = URL.createObjectURL(new Blob([toCsv(lines)], { type: "text/csv;charset=utf-8" }));
  const link = el("a", { href: url, download: "carereturn_classement.csv" });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function loadBatchExample() {
  try {
    const response = await fetch("exemple.csv");
    if (!response.ok) throw new Error();
    scoreFile(new File([await response.blob()], "exemple.csv"));
  } catch {
    batchError(new ApiError("Exemple indisponible.", "Le service ne répond pas. Réessayez dans un instant.", { retry: true }), loadBatchExample);
    checkHealth();
  }
}

/* ---------- Start ---------- */

buildForm();
syncForm();
resetResult();
renderService();
$("columns-body").replaceChildren(...[...REQUIRED_FIELDS, ...FIELDS.filter((f) => !f.required)].map((field) =>
  el("tr", {}, el("td", {}, field.name), el("td", {}, field.label, field.required ? "" : el("small", {}, " (facultatif)")), el("td", {}, acceptedValues(field)))));

form.addEventListener("submit", submitForm);
form.addEventListener("input", (event) => {
  const question = QUESTIONS.find((q) => event.target.name === `q-${q.id}`);
  if (question) applyPreset(question);
  formChanged();
  if (submitted) showFormErrors(readForm().errors, false);
});
$("form-example").addEventListener("click", () => fillForm(EXAMPLE_STAY, "Exemple fictif chargé. Lancez le calcul pour voir son score."));
$("form-clear").addEventListener("click", () => fillForm({}, "Une réponse par ligne. Si aucune ne correspond exactement au dossier, choisissez « Autre » pour préciser."));
$("health-retry").addEventListener("click", checkHealth);

$("file").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) scoreFile(file);
  event.target.value = ""; // Allows importing the same file again after a fix.
});
$("batch-example").addEventListener("click", loadBatchExample);
const drop = $("drop");
for (const type of ["dragover", "drop"]) {
  window.addEventListener(type, (event) => event.preventDefault()); // A missed drop must not leave the page.
}
drop.addEventListener("dragover", () => drop.classList.add("over"));
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  drop.classList.remove("over");
  const [file] = event.dataTransfer.files;
  if (file) scoreFile(file);
});

window.addEventListener("hashchange", () => route());
route(false);
checkHealth();
