import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "HollowSpace — Transit Detection & Vetting",
  description: "Transit detection & vetting for Kepler and TESS light curves.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable} dark`}>
      <body className="bg-[#0B0D10] font-sans text-[#E6EAF0] antialiased selection:bg-[#38BDF8]/25 selection:text-[#E6EAF0]">
        {children}
      </body>
    </html>
  );
}
