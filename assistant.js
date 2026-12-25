// Semantic search assistant for harshitha-ml.github.io
// A Hugging Face sentence-embedding model (all-MiniLM-L6-v2, about 23 MB) runs in the visitor's
// browser with Transformers.js. Questions are matched by meaning to answers written from my CV,
// so every answer is my own wording and nothing is generated or sent to a server.

import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1";

env.allowLocalModels = false;

const EMBED_MODEL = "Xenova/all-MiniLM-L6-v2";
const MIN_SCORE = 0.24;     // below this, the question is not about my profile
const SECOND_MARGIN = 0.04; // also show the runner-up answer when it is almost as close

// Each entry: what it is about (used for matching) and the answer shown.
const KB = [
  { about: "who are you, introduction, about yourself, background, summary",
    answer: "I'm Harshitha Chollangi. I have a Master's in Data Science from Western Michigan University and work as a developer at Kalamazoo Valley Community College in Kalamazoo, Michigan. I plan to apply for a PhD and hope to work in research and teaching." },
  { about: "research interests, research areas, what research topics, focus, field, LLM inference, speculative decoding, adaptive computation, uncertainty, reliability, trustworthy AI, agents, RAG, data systems, data analysis, multilingual NLP",
    answer: "My research interests are efficient LLM inference (speculative decoding, adaptive computation), trustworthy AI (uncertainty estimation in language models), LLM agents and retrieval-augmented generation (RAG), AI for data systems, and multilingual NLP." },
  { about: "open to collaborate, volunteer, join research group or lab, contribute to research, availability, part-time",
    answer: "Yes. I'm looking to contribute to research projects part-time, alongside my full-time job, especially in groups working on LLM agents, RAG, or data systems for machine learning. You can leave me a message here or email chollangi.harshitha@gmail.com." },
  { about: "PhD plans, graduate school, future goals, career goal, professor, teaching",
    answer: "My long-term goal is to do a PhD in computer science or AI and become a professor who does research and teaches." },
  { about: "education, degrees, master's, university, college, where did you study, undergraduate, bachelor",
    answer: "I have a Master of Science in Data Science from Western Michigan University (2022 to 2024) and a Bachelor of Technology in Computer Science and Engineering from Jawaharlal Nehru Technological University, Hyderabad (2016 to 2020)." },
  { about: "publications, papers, preprint, published research, TechRxiv, arXiv, looped language models, depth tax, speculative decoding uncertainty",
    answer: "I have three preprints, all with Sri Surya Sameer Vaddhiparthy and SVSLN Suhas Vaddhiparthy: \"The Depth Tax: How Looped Language Models Spend Recurrence Across Languages\" (arXiv, 2026), \"Speculative Decoding Already Knows Where Your Model Is Unsure\" (arXiv, 2026), and \"A Report on Data Science Project: Management, Strategy, and Key Deliverables\" (TechRxiv, 2024). They're linked in the Publications section." },
  { about: "research experience, IIIT Hyderabad, research scholar, IoT, smart city, Living Lab, sensors",
    answer: "Since 2026 I have been a researcher on large language models, with Sri Surya Sameer Vaddhiparthy and SVSLN Suhas Vaddhiparthy; that work produced two arXiv preprints in December 2026, on looped language models across languages and on speculative decoding as an error detector. Before that, I was a research scholar at IIIT Hyderabad from March to July 2022. I worked on the Living Lab, a campus IoT testbed for smart city research: I implemented parts of the IUDX-RS API layer for real-time sensor data, integrated OneM2M middleware, and supported air quality, weather, water and power monitoring systems." },
  { about: "current job, KVCC, Kalamazoo Valley Community College, what do you do now, work, Airflow, ETL, cron jobs, WebFOCUS",
    answer: "Since August 2026 I've been a developer at Kalamazoo Valley Community College. I build and maintain Apache Airflow DAGs for scheduled ETL and cron jobs, and develop WebFOCUS reports using SQL and HTML." },
  { about: "previous jobs, ShrinQ, data scientist, customer segmentation, predictive analytics, Forman Technology Group, Western Michigan University student job, IT manager, Mazevo",
    answer: "Before KVCC, I was a data scientist at ShrinQ Consulting Group (July 2025 to March 2026), building and deploying machine learning models for customer segmentation and predictive analytics with Python and SQL, and automating data pipelines to cut ETL time by 30%. Before that, I was a data scientist at Forman Technology Group (August 2024 to March 2025), working on statistical analysis and data warehousing. During my Master's I was a Student IT Manager at Western Michigan University, managing room scheduling in Mazevo and analyzing booking data." },
  { about: "industry experience, TCS, Tata Consultancy Services, Western Union, data engineering, data scientist, Azure ML, fraud detection, Power BI, PySpark, Kafka, AWS, Exposys, NLP, MongoDB",
    answer: "I worked at Tata Consultancy Services from April 2021 to August 2022 as an Assistant System Engineer and Data Scientist for Western Union. I built custom ML models with Python, scikit-learn and Azure ML for fraud detection, did predictive analysis with Power BI, and maintained data pipelines with PySpark, Airflow, Kafka and AWS for operations in over 50 countries. Before that, at Exposys Data Labs, I set up MongoDB and Cassandra on Google Cloud and built a 40-language translator app in Python." },
  { about: "RAG project, retrieval-augmented generation experience, chat with PDFs, LangChain, FAISS, Gemini, LLM application",
    answer: "My main RAG project is \"Chat with Multiple PDFs\", a Streamlit app that answers questions across several PDF and text files using LangChain, Gemini Pro and FAISS, with sliding-window chunking for better retrieval. It's on my GitHub." },
  { about: "AI-generated text detection, classifier, LLM-generated text, NLP project, accuracy",
    answer: "I built a classifier that tells LLM-generated text from human-written text, with 95% accuracy on the test set, using Python and scikit-learn, plus a Tableau dashboard for the results." },
  { about: "LLM from scratch, GPT, transformer, PyTorch, pretraining, fine-tuning, attention",
    answer: "I implemented a GPT-style language model in PyTorch, following the book Build a Large Language Model (From Scratch), including attention, pretraining and fine-tuning." },
  { about: "projects, portfolio, what have you built, GitHub, reinforcement learning, PPO, Bayesian, MCMC, image captioning",
    answer: "My projects include a RAG app for chatting with PDFs, an image captioning model with visual attention, an AI-generated text detector, a GPT-style LLM built from scratch, a PPO reinforcement learning game agent, and Bayesian survival modeling with MCMC in PyMC. They're all listed in the Projects section and on github.com/harshitha-ml." },
  { about: "forecasting, LSTM, forex, Azure Databricks, health prediction, stroke, breast cancer, R, Shiny, XGBoost",
    answer: "I also built LSTM models for forex forecasting on Azure Databricks, and stroke and breast cancer prediction models in R with XGBoost and a Shiny app for risk scoring." },
  { about: "skills, do you know, programming languages, tools, frameworks, libraries, technologies, tech stack, Python, PyTorch, TensorFlow, SQL, cloud",
    answer: "I work in Python, R, SQL, Java and PHP. For ML I use PyTorch, TensorFlow, scikit-learn, XGBoost and PyMC; for LLMs, LangChain, LlamaIndex, Ollama and FAISS; and for data, Apache Airflow, Spark, Kafka, PostgreSQL, Snowflake, AWS, Azure and GCP." },
  { about: "awards, honors, recognition, achievements",
    answer: "Awards: Celebration of Excellence at Western Michigan University (2024), the Special Initiative Award (2022) and Fresco Play Miles Award (2021) at Tata Consultancy Services, and the IoT Challenge by i3indya Technologies at IIT Bombay (2018)." },
  { about: "contact, email, how to reach you, LinkedIn, CV, resume",
    answer: "You can email me at chollangi.harshitha@gmail.com, leave a message here, or find me on LinkedIn (linkedin.com/in/chharshitha). My CV is linked at the top of the page." },
  { about: "this chatbot, how does this assistant work, what model, Hugging Face",
    answer: "This assistant runs a Hugging Face embedding model (all-MiniLM-L6-v2) in your browser with Transformers.js. It matches your question to answers written from my CV, so nothing is sent to a server and it never makes up facts." }
];

const ACRONYMS = [
  [/\brag\b/gi, "retrieval-augmented generation (RAG)"],
  [/\bkvcc\b/gi, "Kalamazoo Valley Community College (KVCC) job"],
  [/\bwmu\b/gi, "Western Michigan University (WMU)"],
  [/\biiit\b/gi, "IIIT Hyderabad research"],
  [/\btcs\b/gi, "Tata Consultancy Services (TCS)"],
  [/\bllms?\b/gi, "large language models (LLM)"],
  [/\bml\b/gi, "machine learning"],
  [/\bcv\b/gi, "CV resume"]
];
const expand = (q) => ACRONYMS.reduce((s, [re, rep]) => s.replace(re, rep), q);
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

let embedder = null, vecs = null, loading = null;

function load() {
  if (loading) return loading;
  loading = (async () => {
    embedder = await pipeline("feature-extraction", EMBED_MODEL, { dtype: "q8", device: "wasm" });
    vecs = (await embedder(KB.map(k => k.about + ". " + k.answer), { pooling: "mean", normalize: true })).tolist();
    return true;
  })();
  loading.catch(() => { loading = null; });
  return loading;
}

async function rank(question) {
  const q = (await embedder(expand(question), { pooling: "mean", normalize: true })).tolist()[0];
  return vecs.map((v, i) => ({ i, score: dot(q, v) })).sort((a, b) => b.score - a.score);
}

async function ask(question) {
  if (!vecs) throw new Error("not-loaded");
  const [top, second] = await rank(question);
  if (top.score < MIN_SCORE) return { text: null, score: top.score };
  let text = KB[top.i].answer;
  if (second && second.score >= MIN_SCORE && top.score - second.score < SECOND_MARGIN) text += "\n\n" + KB[second.i].answer;
  return { text, score: top.score };
}

window.HCAI = { load, ask, isReady: () => !!vecs, _rank: rank };
