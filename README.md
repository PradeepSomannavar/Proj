# CarScan AI

CarScan AI is a unified web application that integrates a computer vision-based car damage detection system with an AI-driven multi-agent cost estimation pipeline. The application provides a seamless, professional end-to-end insurance adjustment workflow, from scanning vehicle damage to generating comprehensive repair estimates.

## Features

- **Damage Detection:** Upload car images and let the AI instantly detect damaged parts using YOLOv8.
- **Cost Estimation:** Employs an intelligent multi-agent pipeline (via LangChain & LangGraph) to analyze the damage, fetch real-time parts pricing, and calculate labor rates based on your location.
- **Unified Dashboard:** A beautiful, responsive, and easy-to-use frontend powered by Tailwind CSS-inspired styling and Vanilla JavaScript.
- **Report Generation:** Export comprehensive repair estimations to PDF effortlessly.

## Project Structure

- `main.py`: The core FastAPI application serving both static assets and API endpoints.
- `cost_agents.py`: Contains the LangChain agents and LangGraph state logic used for the advanced cost estimation pipeline.
- `static/`: Contains the frontend UI files including `index.html` (Damage Detection) and `estimate.html` (Cost Estimation dashboard) along with CSS styles.
- `requirements.txt`: Project dependencies.

## Prerequisites

- Python 3.9+
- A Google Gemini API key (for the LLM powered cost-agents)
- A Tavily API key (for web search capabilities in agents)

## Setup & Installation

1. **Clone the repository (or navigate to the project directory):**
   ```bash
   git clone https://github.com/PradeepSomannavar/Proj.git
   cd Proj
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   Create a `.env` file in the project root directory and add the following keys. Example:
   ```env
   GOOGLE_API_KEY="your_google_gemini_api_key"
   TAVILY_API_KEY="your_tavily_api_key"
   ```

## Running the Application

1. **Start the FastAPI server:**
   You can run the application directly using python, which will invoke `uvicorn` under the hood on port 8000:
   ```bash
   python main.py
   ```
   *Alternatively, run it explicitly with uvicorn:*
   ```bash
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```

2. **Access the application:**
   Open your browser and navigate to:
   [http://localhost:8000](http://localhost:8000)

## Usage
- On the **Damage Detection** page, upload an image of a damaged car to receive instantly mapped bounding boxes highlighting the damaged areas.
- Proceed to the **Estimation Dashboard** where you can confirm the discovered damages, specify the make/model and location, and prompt the AI agents to research real-time cost estimations for replacement parts and labor.
- Once the pipeline finishes processing, review the generated report right from the interface.
