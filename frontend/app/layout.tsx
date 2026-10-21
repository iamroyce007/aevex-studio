import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";
import Providers from "./providers";

export const metadata: Metadata = { title: "AEVEX Studio", description: "AI video de-aging and facial editing" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen">
        <Providers>
          <header className="h-12 flex items-center gap-6 px-4 border-b border-line bg-panel/80 backdrop-blur sticky top-0 z-20">
            <Link href="/" className="font-semibold tracking-wide">
              <span className="text-accent">AEVEX</span> Studio
            </Link>
            <nav className="text-sm text-mute flex gap-4">
              <Link href="/" className="hover:text-text">Projects</Link>
              <Link href="/characters" className="hover:text-text">Characters</Link>
              <Link href="/models" className="hover:text-text">Models</Link>
            </nav>
            <div className="ml-auto text-xs text-mute">Outputs carry AI-modification disclosure metadata</div>
          </header>
          {children}
        </Providers>
      </body>
    </html>
  );
}
