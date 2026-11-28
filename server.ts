import 'dotenv/config';
import express, { Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MODEL_NAME = 'gemini-4-hydrogen';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    return null;
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function handleGeminiError(error: unknown, res: Response): void {
  const errObj = error as { status?: number; message?: string; code?: string };
  const status = typeof errObj?.status === 'number' ? errObj.status : 500;
  const rawMessage = errObj?.message || 'Unexpected error communicating with Gemini API.';

  if (status === 403 || rawMessage.includes('PERMISSION_DENIED') || rawMessage.includes('API_KEY_INVALID')) {
    res.status(403).json({
      error: 'Gemini API authentication failed. Please verify your GEMINI_API_KEY in Settings > Secrets.',
    });
    return;
  }
  if (status === 429 || rawMessage.includes('RESOURCE_EXHAUSTED')) {
    res.status(429).json({
      error: 'Gemini API rate limit reached. Please wait a moment and try again, or check your quota in Settings > Secrets.',
    });
    return;
  }
  res.status(status >= 400 && status < 600 ? status : 500).json({
    error: rawMessage,
  });
}

async function startServer(): Promise<void> {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    const apiKeyConfigured = Boolean(
      process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim() !== 'MY_GEMINI_API_KEY'
    );
    res.json({ status: 'ok', aiReady: apiKeyConfigured });
  });

  app.post('/api/analyze', async (req: Request, res: Response) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured. Add your key in Settings > Secrets to generate AI explanations.',
      });
      return;
    }

    const payload = req.body?.evaluationSummary;
    if (!payload || typeof payload !== 'object') {
      res.status(400).json({ error: 'Missing or invalid evaluationSummary payload.' });
      return;
    }

    const serializedSummary = JSON.stringify(payload, null, 2);
    if (serializedSummary.length > 60000) {
      res.status(400).json({ error: 'Evaluation summary payload is too large.' });
      return;
    }

    try {
      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Analyze the following real, browser-computed machine learning evaluation results and write a comprehensive, educational report. Remember: ONLY cite exact numbers present in the JSON below. Never fabricate or alter any metric.\n\n${serializedSummary}`,
        config: {
          systemInstruction: [
            'You are a Senior Machine Learning Engineer, Data Scientist, and Technical Educator.',
            'Your task is to explain real machine learning evaluation results computed in the user browser.',
            'STRICT ACCURACY RULE: Never invent, estimate, or alter any numerical metric. Quote only exact figures from the provided evaluation JSON.',
            'Explain WHY the best model outperformed others, WHERE weaker models failed (e.g., linear assumptions, overfitting gap, class imbalance, variance, feature scale sensitivity), and HOW to fix data quality or modeling issues.',
            'Write in clear, concise, beginner-friendly yet technically rigorous prose.',
          ].join(' '),
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              datasetOverview: {
                type: Type.STRING,
                description: 'Summary of row count, column types, target variable, task type, and split/validation configuration.',
              },
              algorithmsTested: {
                type: Type.STRING,
                description: 'Overview of the algorithms evaluated or external prediction file evaluated and why their inductive biases suit or struggle with this problem.',
              },
              modelEvaluationResults: {
                type: Type.STRING,
                description: 'Detailed narrative comparing exact computed test and cross-validation metrics across all evaluated models.',
              },
              bestPerformingModel: {
                type: Type.STRING,
                description: 'Explanation of which model won on the primary evaluation metric, its train-vs-test stability, and why it fits the dataset structure.',
              },
              modelWeaknesses: {
                type: Type.STRING,
                description: 'Breakdown of observed overfitting, underfitting, error patterns, confusion pairs, or high residuals.',
              },
              dataQualityProblems: {
                type: Type.STRING,
                description: 'Assessment of missing values, duplicate records, class imbalance, small sample size, or data leakage risks.',
              },
              recommendations: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: 'Concrete, prioritized next steps to improve generalization, data hygiene, and feature engineering.',
              },
              finalConclusion: {
                type: Type.STRING,
                description: 'Executive takeaway summarizing readiness, reliability, and recommended deployment or iteration path.',
              },
            },
            required: [
              'datasetOverview',
              'algorithmsTested',
              'modelEvaluationResults',
              'bestPerformingModel',
              'modelWeaknesses',
              'dataQualityProblems',
              'recommendations',
              'finalConclusion',
            ],
          },
        },
      });

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        res.status(502).json({ error: 'Gemini returned an empty response.' });
        return;
      }
      const parsed = JSON.parse(rawText);
      res.json({ report: parsed });
    } catch (error) {
      handleGeminiError(error, res);
    }
  });

  app.post('/api/ask', async (req: Request, res: Response) => {
    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured. Add your key in Settings > Secrets to use AI Q&A.',
      });
      return;
    }

    const question = typeof req.body?.question === 'string' ? req.body.question.trim() : '';
    const evaluationSummary = req.body?.evaluationSummary;
    if (!question || question.length > 1500) {
      res.status(400).json({ error: 'Please provide a concise question (1-1500 characters).' });
      return;
    }
    if (!evaluationSummary || typeof evaluationSummary !== 'object') {
      res.status(400).json({ error: 'Missing evaluation context.' });
      return;
    }

    try {
      const response = await ai.models.generateContent({
        model: MODEL_NAME,
        contents: `Evaluation Context:\n${JSON.stringify(evaluationSummary, null, 2)}\n\nUser Question: ${question}`,
        config: {
          systemInstruction:
            'You are a Senior ML Engineer answering a question strictly based on the provided evaluation metrics and diagnostics. Never invent numbers. Keep answers practical, accurate, and easy to understand.',
        },
      });

      res.json({ answer: (response.text ?? '').trim() });
    } catch (error) {
      handleGeminiError(error, res);
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ML Model Checker AI server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
