// Description of the model inputs. Mirrors src/carereturn/api/schemas.py: names,
// bounds and accepted values must stay identical to the `Encounter` schema.
// Code labels are translated from data/raw/IDS_mapping.csv.

export const MAX_BATCH_SIZE = 1000;

// Death or hospice: outside the population the model was built on.
export const EXCLUDED_DISCHARGE_CODES = new Set(["11", "13", "14", "19", "20", "21"]);

const ADMISSION_TYPES = {
  "Type d’admission": [
    ["1", "Urgence"],
    ["2", "Semi-urgence"],
    ["3", "Programmée"],
    ["4", "Nouveau-né"],
    ["7", "Centre de traumatologie"],
  ],
  "Information manquante": [
    ["5", "Non disponible"],
    ["6", "Champ vide dans la source"],
    ["8", "Sans correspondance"],
  ],
};

const ADMISSION_SOURCES = {
  "Adressé par": [
    ["7", "Service des urgences"],
    ["1", "Médecin"],
    ["2", "Consultation ou clinique"],
    ["3", "Réseau de soins (HMO)"],
    ["8", "Justice ou forces de l’ordre"],
  ],
  "Transféré depuis": [
    ["4", "Un hôpital"],
    ["5", "Un établissement de soins infirmiers (SNF)"],
    ["6", "Un autre établissement de santé"],
    ["10", "Un hôpital de proximité (critical access)"],
    ["18", "Un autre service de soins à domicile"],
    ["19", "Le même service de soins à domicile (réadmission)"],
    ["22", "Le même hôpital, séjour facturé à part"],
    ["25", "Un centre de chirurgie ambulatoire"],
    ["26", "Un établissement de soins palliatifs"],
  ],
  Naissance: [
    ["11", "Accouchement normal"],
    ["12", "Accouchement prématuré"],
    ["13", "Nouveau-né malade"],
    ["14", "Naissance hors établissement"],
    ["23", "Né dans cet hôpital"],
    ["24", "Né hors de cet hôpital"],
  ],
  "Information manquante": [
    ["9", "Non disponible"],
    ["15", "Non disponible"],
    ["17", "Champ vide dans la source"],
    ["20", "Sans correspondance"],
    ["21", "Inconnue ou non valide"],
  ],
};

const DISCHARGES = {
  Domicile: [
    ["1", "Retour à domicile"],
    ["6", "Domicile avec soins à domicile"],
    ["8", "Domicile avec perfusion à domicile"],
    ["7", "Sortie contre avis médical"],
  ],
  "Autre établissement": [
    ["2", "Autre hôpital de court séjour"],
    ["3", "Établissement de soins infirmiers (SNF)"],
    ["4", "Établissement de soins intermédiaires (ICF)"],
    ["5", "Autre type d’hospitalisation"],
    ["10", "Autre hôpital, suivi néonatal"],
    ["15", "Même établissement, lit de soins de suite (swing bed)"],
    ["22", "Centre de rééducation"],
    ["23", "Hôpital de long séjour"],
    ["24", "Établissement infirmier agréé Medicaid seul"],
    ["27", "Établissement de santé fédéral"],
    ["28", "Hôpital ou unité psychiatrique"],
    ["29", "Hôpital de proximité (critical access)"],
    ["30", "Autre établissement de santé"],
  ],
  "Suite des soins": [
    ["9", "Hospitalisé dans ce même hôpital"],
    ["12", "Encore patient ou attendu en ambulatoire"],
    ["16", "Ambulatoire dans un autre établissement"],
    ["17", "Ambulatoire dans cet établissement"],
  ],
  "Information manquante": [
    ["18", "Champ vide dans la source"],
    ["25", "Sans correspondance"],
    ["26", "Inconnue ou non valide"],
  ],
};

// Values seen by the model; the interface offers the usual ones, in French.
const SPECIALTIES = [
  ["AllergyandImmunology", "Allergologie et immunologie"],
  ["Anesthesiology", "Anesthésie"],
  ["Cardiology", "Cardiologie"],
  ["Surgery-General", "Chirurgie générale"],
  ["Surgery-Cardiovascular", "Chirurgie cardiovasculaire"],
  ["Surgery-Cardiovascular/Thoracic", "Chirurgie cardiovasculaire et thoracique"],
  ["Surgery-Plastic", "Chirurgie plastique"],
  ["Surgery-Thoracic", "Chirurgie thoracique"],
  ["Surgery-Vascular", "Chirurgie vasculaire"],
  ["Endocrinology", "Endocrinologie"],
  ["Gastroenterology", "Gastroentérologie"],
  ["Gynecology", "Gynécologie"],
  ["ObstetricsandGynecology", "Gynécologie-obstétrique"],
  ["Hematology", "Hématologie"],
  ["Hematology/Oncology", "Hématologie-oncologie"],
  ["InfectiousDiseases", "Maladies infectieuses"],
  ["Family/GeneralPractice", "Médecine générale"],
  ["Hospitalist", "Médecine hospitalière"],
  ["InternalMedicine", "Médecine interne"],
  ["PhysicalMedicineandRehabilitation", "Médecine physique et réadaptation"],
  ["Nephrology", "Néphrologie"],
  ["Surgery-Neuro", "Neurochirurgie"],
  ["Neurology", "Neurologie"],
  ["Oncology", "Oncologie"],
  ["Ophthalmology", "Ophtalmologie"],
  ["Otolaryngology", "ORL"],
  ["Orthopedics", "Orthopédie"],
  ["Orthopedics-Reconstructive", "Orthopédie reconstructrice"],
  ["Pediatrics", "Pédiatrie"],
  ["Pediatrics-Endocrinology", "Pédiatrie, endocrinologie"],
  ["Pediatrics-CriticalCare", "Pédiatrie, soins intensifs"],
  ["Pulmonology", "Pneumologie"],
  ["Podiatry", "Podologie"],
  ["Psychiatry", "Psychiatrie"],
  ["Psychology", "Psychologie"],
  ["Radiologist", "Radiologie"],
  ["Rheumatology", "Rhumatologie"],
  ["Emergency/Trauma", "Urgences et traumatologie"],
  ["Urology", "Urologie"],
];
const OTHER_KNOWN_SPECIALTIES = [
  "Anesthesiology-Pediatric", "Cardiology-Pediatric", "DCPTEAM", "Dentistry", "Dermatology",
  "Endocrinology-Metabolism", "Neurophysiology", "Obsterics&Gynecology-GynecologicOnco",
  "Obstetrics", "Osteopath", "OutreachServices", "Pathology", "Pediatrics-AllergyandImmunology",
  "Pediatrics-EmergencyMedicine", "Pediatrics-Hematology-Oncology",
  "Pediatrics-InfectiousDiseases", "Pediatrics-Neurology", "Pediatrics-Pulmonology",
  "Perinatology", "PhysicianNotFound", "Proctology", "Psychiatry-Addictive",
  "Psychiatry-Child/Adolescent", "Radiology", "Resident", "Speech", "SportsMedicine", "Surgeon",
  "Surgery-Colon&Rectal", "Surgery-Maxillofacial", "Surgery-Pediatric",
  "Surgery-PlasticwithinHeadandNeck", "SurgicalSpecialty",
];
export const KNOWN_SPECIALTIES = new Set([
  ...SPECIALTIES.map(([value]) => value),
  ...OTHER_KNOWN_SPECIALTIES,
]);

const AGES = Array.from({ length: 10 }, (_, i) => [
  `[${i * 10}-${i * 10 + 10})`,
  `${i * 10} à ${i * 10 + 9} ans`,
]);

const DOSES = [
  ["No", "Non prescrit"],
  ["Steady", "Dose stable"],
  ["Up", "Dose augmentée"],
  ["Down", "Dose diminuée"],
];

const int = (name, label, min, max, extra = {}) => ({
  name, label, min, max, type: "int", required: true, ...extra,
});
const choice = (name, label, options, extra = {}) => ({
  name, label, options, type: "choice", required: true, ...extra,
});
const code = (name, label, groups, extra = {}) => ({
  name, label, groups, options: Object.values(groups).flat(), type: "code", required: true, ...extra,
});
const optional = { required: false };
const diagnosis = (name, label) => ({
  name, label, type: "icd9", ...optional, hint: "Code CIM-9, par exemple 428 ou 250.83",
});

// Form layout: sections in order, each with its fields.
export const SECTIONS = [
  {
    id: "sejour",
    title: "Patient et séjour",
    fields: [
      choice("age", "Tranche d’âge", AGES, {
        segmented: true, chip: (value) => value.replace(/^\[(\d+)-(\d+)\)$/, (_, a, b) => `${a}–${b - 1}`),
      }),
      int("time_in_hospital", "Durée du séjour", 1, 30, { short: "Durée, en jours" }),
      code("admission_type_id", "Type d’admission", ADMISSION_TYPES),
      code("admission_source_id", "Provenance", ADMISSION_SOURCES),
      code("discharge_disposition_id", "Destination de sortie", DISCHARGES, { wide: true }),
    ],
  },
  {
    id: "antecedents",
    title: "Recours aux soins dans l’année précédente",
    fields: [
      int("number_inpatient", "Hospitalisations", 0, 100),
      int("number_emergency", "Passages aux urgences", 0, 100),
      int("number_outpatient", "Consultations externes", 0, 100),
    ],
  },
  {
    id: "actes",
    title: "Examens et actes pendant le séjour",
    fields: [
      int("num_lab_procedures", "Examens de laboratoire", 0, 200, { short: "Examens de labo" }),
      int("num_procedures", "Actes hors laboratoire", 0, 20, { short: "Actes hors labo" }),
      int("num_medications", "Médicaments différents administrés", 0, 100, { short: "Médicaments différents" }),
      int("number_diagnoses", "Diagnostics enregistrés", 0, 20, { short: "Diagnostics" }),
      choice("A1Cresult", "HbA1c", [
        ["None", "Non réalisée"], ["Norm", "Normale"], [">7", "> 7 %"], [">8", "> 8 %"],
      ], { segmented: true }),
      choice("max_glu_serum", "Glycémie maximale (mg/dL)", [
        ["None", "Non réalisée"], ["Norm", "Normale"], [">200", "> 200"], [">300", "> 300"],
      ], { segmented: true }),
    ],
  },
  {
    id: "traitement",
    title: "Traitement du diabète",
    fields: [
      choice("diabetesMed", "Antidiabétique prescrit", [["No", "Non"], ["Yes", "Oui"]], {
        segmented: true,
      }),
      choice("change", "Traitement modifié pendant le séjour", [["No", "Non"], ["Ch", "Oui"]], {
        segmented: true,
      }),
      choice("insulin", "Insuline", DOSES.map(([v, l]) => [v, l.replace("prescrit", "prescrite")]), {
        segmented: true,
      }),
    ],
  },
  {
    id: "diagnostics",
    title: "Diagnostics et spécialité",
    optional: true,
    fields: [
      diagnosis("diag_1", "Diagnostic principal"),
      diagnosis("diag_2", "Diagnostic secondaire"),
      diagnosis("diag_3", "Diagnostic additionnel"),
      { name: "medical_specialty", label: "Spécialité du médecin à l’admission", type: "text",
        maxLength: 80, options: SPECIALTIES, ...optional },
    ],
  },
  {
    id: "medicaments",
    title: "Antidiabétiques, molécule par molécule",
    optional: true,
    fields: [
      ["metformin", "Metformine"], ["repaglinide", "Répaglinide"], ["nateglinide", "Natéglinide"],
      ["chlorpropamide", "Chlorpropamide"], ["glimepiride", "Glimépiride"],
      ["glipizide", "Glipizide"], ["glyburide", "Glibenclamide (glyburide)"],
      ["pioglitazone", "Pioglitazone"], ["rosiglitazone", "Rosiglitazone"], ["acarbose", "Acarbose"],
    ].map(([name, label]) => choice(name, label, DOSES, optional)),
  },
  {
    id: "historique",
    title: "Séjours hospitaliers antérieurs",
    optional: true,
    fields: [
      int("prior_encounters", "Nombre de séjours antérieurs", 0, 100, { ...optional, formMin: 1 }),
      int("prior_emergency_admissions", "Dont admissions en urgence", 0, 100, optional),
      { name: "prior_mean_time_in_hospital", label: "Durée moyenne de ces séjours", type: "float",
        min: 1, max: 30, unit: "jours", ...optional },
      int("prev_time_in_hospital", "Durée du dernier séjour", 1, 30, { ...optional, unit: "jours" }),
      int("prev_num_medications", "Médicaments, dernier séjour", 0, 100, optional),
      int("prev_number_diagnoses", "Diagnostics, dernier séjour", 0, 20, optional),
      diagnosis("prev_diag_1", "Diagnostic principal, dernier séjour"),
      code("prev_discharge_disposition_id", "Destination de sortie, dernier séjour", DISCHARGES, {
        ...optional, wide: true,
      }),
    ],
  },
];

// How the form asks for the 17 required fields. A preset is one answer that
// states several fields at once; "other" shows the fields themselves. Presets
// only hold what their label says: nothing is filled in before the user picks one.
// The treatment presets follow the source data, where a changed insulin dose always
// comes with diabetesMed=Yes and change=Ch, and no medication with change=No.
export const QUESTIONS = [
  { id: "age", label: "Âge", fields: ["age"] },
  {
    id: "admission", label: "Entrée à l’hôpital",
    fields: ["admission_type_id", "admission_source_id"],
    presets: [
      ["Par les urgences", { admission_type_id: 1, admission_source_id: 7 }],
      ["Programmée, par un médecin", { admission_type_id: 3, admission_source_id: 1 }],
      ["Semi-urgente, par un médecin", { admission_type_id: 2, admission_source_id: 1 }],
    ],
    other: "Autre situation",
  },
  {
    id: "sortie", label: "Sortie vers",
    fields: ["discharge_disposition_id"],
    presets: [
      ["Domicile", { discharge_disposition_id: 1 }],
      ["Domicile avec soins", { discharge_disposition_id: 6 }],
      ["Soins infirmiers (SNF)", { discharge_disposition_id: 3 }],
      ["Autre hôpital, court séjour", { discharge_disposition_id: 2 }],
      ["Rééducation", { discharge_disposition_id: 22 }],
    ],
    other: "Autre destination",
  },
  {
    id: "chiffres", label: "Pendant le séjour", hint: "Nombres relevés dans le dossier", numbers: true,
    fields: ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses"],
  },
  {
    id: "annee", label: "Dans l’année précédente", hint: "Hospitalisations, urgences, consultations externes",
    fields: ["number_inpatient", "number_emergency", "number_outpatient"],
    presets: [["Aucun des trois", { number_inpatient: 0, number_emergency: 0, number_outpatient: 0 }]],
    other: "Au moins un", clearOnOther: true, fillZero: true,
  },
  {
    id: "tests", label: "HbA1c et glycémie", hint: "Mesurées pendant le séjour",
    fields: ["A1Cresult", "max_glu_serum"],
    presets: [
      ["Aucune", { A1Cresult: "None", max_glu_serum: "None" }],
      ["HbA1c seule", { max_glu_serum: "None" }],
      ["Glycémie seule", { A1Cresult: "None" }],
    ],
    other: "Les deux", clearOnOther: true,
  },
  {
    id: "traitement", label: "Traitement du diabète",
    fields: ["insulin", "diabetesMed", "change"],
    presets: [
      ["Aucun", { insulin: "No", diabetesMed: "No", change: "No" }],
      ["Médicament sans insuline", { insulin: "No", diabetesMed: "Yes" }],
      ["Insuline, dose stable", { insulin: "Steady", diabetesMed: "Yes" }],
      ["Insuline augmentée", { insulin: "Up", diabetesMed: "Yes", change: "Ch" }],
      ["Insuline diminuée", { insulin: "Down", diabetesMed: "Yes", change: "Ch" }],
    ],
    other: "Autre cas",
  },
];

export const FIELDS = SECTIONS.flatMap((section) => section.fields);
export const FIELD_BY_NAME = new Map(FIELDS.map((field) => [field.name, field]));
export const REQUIRED_FIELDS = FIELDS.filter((field) => field.required);

const ICD9 = /^(\?|[VE]?\d{1,3}(\.\d{1,2})?)$/;

/** Label of an accepted value, or the raw value when it has none. */
export function valueLabel(name, value) {
  const match = FIELD_BY_NAME.get(name)?.options?.find(([v]) => v === String(value));
  return match ? match[1] : String(value);
}

/** Short description of what a field accepts. */
export function acceptedValues(field) {
  if (field.type === "int") return `entier de ${field.min} à ${field.max}`;
  if (field.type === "float") return `nombre de ${field.min} à ${field.max}`;
  if (field.type === "icd9") return "code CIM-9, ex. 428, 250.83, V57";
  if (field.type === "text") return "spécialité en anglais, ex. Cardiology";
  if (field.type === "code") {
    return `code parmi ${field.options.map(([v]) => Number(v)).sort((a, b) => a - b).join(", ")}`;
  }
  return field.options.map(([v]) => v).join(" ; ");
}

/**
 * Convert raw text to the JSON value the API expects.
 * Returns {} for an empty optional field, {value} or {error}.
 */
export function parseField(field, raw) {
  const text = String(raw ?? "").trim();
  if (text === "" || (text === "?" && !field.required)) {
    return field.required ? { error: "à renseigner" } : {};
  }
  if (field.type === "int" || field.type === "code") {
    if (!/^\d+([.,]0+)?$/.test(text)) return { error: "nombre entier attendu" };
    const value = parseInt(text, 10);
    if (field.type === "int") {
      return value < field.min || value > field.max
        ? { error: `doit être entre ${field.min} et ${field.max}` }
        : { value };
    }
    // Excluded codes stay valid for a previous stay (hospice does happen).
    const known = field.options.some(([v]) => v === String(value))
      || EXCLUDED_DISCHARGE_CODES.has(String(value)) && field.name.includes("discharge");
    return known ? { value } : { error: "code absent du dictionnaire" };
  }
  if (field.type === "float") {
    if (!/^\d+([.,]\d+)?$/.test(text)) return { error: "nombre attendu" };
    const value = Number(text.replace(",", "."));
    return value < field.min || value > field.max
      ? { error: `doit être entre ${field.min} et ${field.max}` }
      : { value };
  }
  if (field.type === "icd9") {
    const value = text.toUpperCase();
    return ICD9.test(value) ? { value } : { error: "code CIM-9 attendu, ex. 428 ou 250.83" };
  }
  if (field.type === "text") {
    return text.length > field.maxLength
      ? { error: `${field.maxLength} caractères au maximum` }
      : { value: text };
  }
  return field.options.some(([v]) => v === text)
    ? { value: text }
    : { error: `valeurs acceptées : ${acceptedValues(field)}` };
}

// Fictional stay: the API's documented example, plus optional fields.
export const EXAMPLE_STAY = {
  time_in_hospital: 5, num_lab_procedures: 41, num_procedures: 1, num_medications: 12,
  number_outpatient: 2, number_emergency: 0, number_inpatient: 1, number_diagnoses: 7,
  age: "[70-80)", admission_type_id: 1, admission_source_id: 7, discharge_disposition_id: 3,
  A1Cresult: ">7", max_glu_serum: "None", insulin: "Up", change: "Ch", diabetesMed: "Yes",
  diag_1: "428", diag_2: "250.02", diag_3: "401", medical_specialty: "InternalMedicine",
  metformin: "Steady", repaglinide: "No", nateglinide: "No", chlorpropamide: "No",
  glimepiride: "No", glipizide: "No", glyburide: "No", pioglitazone: "No", rosiglitazone: "No",
  acarbose: "No", prior_encounters: 1, prior_emergency_admissions: 1,
  prior_mean_time_in_hospital: 4, prev_time_in_hospital: 4, prev_num_medications: 14,
  prev_number_diagnoses: 7, prev_diag_1: "428", prev_discharge_disposition_id: 1,
};
