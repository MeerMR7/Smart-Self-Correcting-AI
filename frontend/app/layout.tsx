import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Smart Self -Correcting AI (CRAG & Self-RAG)",
  description:
    "A self-correcting AI question-answering system combining Corrective RAG and Self-RAG over LangGraph.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-base-950 font-sans antialiased">
        {children}
      </body>
    </html>
  );
}
