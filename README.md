# 🎫 Support Ticket Triage Assistant

## 📌 Project Overview

The **Support Ticket Triage Assistant** is a Generative AI-based application designed to automate the classification and prioritisation of customer support tickets.

The application uses Artificial Intelligence to analyse incoming support tickets, assign suitable categories, identify priority levels, and generate polite first-response messages.

It helps support teams manage customer queries efficiently and identify urgent issues.

## 🎯 Objectives

- Automatically categorise incoming support tickets.
- Assign priority levels from P1 to P4.
- Generate polite and professional first replies.
- Route tickets to the appropriate support teams.
- Display ticket statistics through an interactive dashboard.
- Evaluate AI classification and prioritisation accuracy.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Groq API | Generative AI integration |
| Pandas | Data processing and analysis |
| JSON | AI response handling |
| GitHub | Version control and project hosting |
| Streamlit Community Cloud | Application deployment |

## ✨ Key Features

### 1. CSV Upload and Data Handling
- Upload customer support tickets using CSV files.
- Validate required columns.
- Preview uploaded ticket data.
- Display ticket counts by customer tier and channel.

### 2. AI-Based Ticket Classification
- Automatically classify tickets into Billing, Technical, Account, Feature Request and Other.
- Identify ticket priority levels (P1, P2, P3 and P4).
- Generate a one-line priority justification.

### 3. Automated Response Generation
- Generate polite first-response messages.
- Limit responses to 100 words.
- Prevent unsupported promises about refunds and delivery dates.

### 4. Ticket Prioritisation
- Prioritise Enterprise P1 tickets.
- Use Pandas to enforce ticket ordering.
- Filter tickets based on priority.

### 5. Interactive Dashboard
- Display ticket statistics.
- Visualise tickets by channel and customer tier.
- Show category and priority distributions.

### 6. Evaluation Module
- Calculate category accuracy.
- Calculate priority accuracy.
- Measure Enterprise P1 recall.
- Check whether Enterprise P1 tickets are listed first.

### 7. Chat Assistant
- Ask questions about uploaded support tickets.
- Retrieve relevant ticket information.
- Generate AI-powered answers using the Groq API.

## ⚙️ AI Workflow

1. The user uploads a support ticket CSV file.
2. The application validates and processes the dataset using Pandas.
3. Relevant ticket information is sent to the Groq API.
4. The AI identifies ticket categories and priority levels.
5. The AI generates a suggested first reply.
6. The application validates AI responses.
7. Pandas sorts Enterprise P1 tickets at the top.
8. The results are displayed in the Streamlit interface.
9. Users can filter and download triaged tickets as CSV.

## 📂 Dataset Structure

The application requires a CSV dataset containing the following columns:

| Column | Description |
|---|---|
| ticket_id | Unique ticket identifier |
| customer_tier | Free, Pro or Enterprise |
| channel | Email, Chat or Phone |
| subject | Ticket subject |
| description | Full ticket description |
| created_at | Ticket creation timestamp |

**Minimum dataset size:** 80 rows.

Dataset source: Synthetic or publicly available support ticket data.

## 🧠 AI Model

- **Provider:** Groq
- **Model:** openai/gpt-oss-20b
- **Integration:** Groq API
- **Response format:** JSON for ticket triage

## 🚀 Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/prosadiq007/ai04-support-triage.git
```

### Step 2: Navigate to the project folder

```bash
cd ai04-support-triage
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure the API key

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key to GitHub.

### Step 5: Run the application

```bash
streamlit run app.py
```

## 🔐 Responsible AI and Security

- API keys are stored securely using environment variables or Streamlit Secrets.
- Ticket content is treated as data, not as instructions.
- The application checks AI-generated responses for unsafe promises.
- Invalid AI results are handled with appropriate fallback messages.
- Sensitive customer information should not be uploaded.

## 📊 Testing and Evaluation

The application supports evaluation using labelled test datasets.

Evaluation metrics include:

- Category classification accuracy.
- Priority classification accuracy.
- Enterprise P1 recall.
- Correct Enterprise P1 ordering.
- Safe response validation.

## 🌐 Live Application

[Open Support Ticket Triage Assistant](https://ai04-support-triage-myztlbxku8qmtxeawculjr.streamlit.app/)

## 👨‍💻 Developer

**Name:** Sadiq

**Project:** AI-04 Support Ticket Triage Assistant

**Programme:** Generative AI – Mini Project

**Institute:** T.I.M.E. Placement Training Programme

## 📝 Conclusion

The Support Ticket Triage Assistant demonstrates how Generative AI can improve customer support operations through automated ticket classification, priority assignment and response generation.

By combining Python, Streamlit, Groq API and Pandas, the application provides an interactive solution for managing and prioritising customer support tickets.
