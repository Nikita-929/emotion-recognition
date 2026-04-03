import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Emotion SNN Dashboard",
  description: "Real-time multimodal emotion analysis",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen">
        {children}
      </body>
    </html>
  );
}