import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "http://localhost:8000",
});

const unwrap = async (request) => {
  try {
    return (await request).data;
  } catch (error) {
    throw new Error(
      error.response?.data?.detail ||
        "Could not reach the backend. Is it running?"
    );
  }
};

export const uploadDataset = (file) => {
  const form = new FormData();
  form.append("file", file);

  return unwrap(api.post("/api/upload", form));
};

export const trainModel = (config) => {
  return unwrap(api.post("/api/train", config));
};

export const predict = (data) => {
  return unwrap(api.post("/api/predict", data));
};