import type { Metadata } from "next";
import { IBM_Plex_Sans } from "next/font/google";
import Link from "next/link";
import "./globals.css";
import Providers from "./providers";

const plex = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-plex" });

export const metadata: Metadata = { title: "AEVEX Studio", description: "Face retouching and de-aging for video" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={plex.variable}>
      <body className="min-h-screen">
        <Providers>
          <header className="h-10 flex items-center gap-5 px-3 border-b border-line bg-panel sticky top-0 z-30">
            <Link href="/" className="font-semibold tracking-tight text-[14px]">AEVEX<span className="text-mute font-normal"> Studio</span></Link>
            <nav className="text-mute flex gap-4">
              <Link href="/" className="hover:text-text">Projects</Link>
              <Link href="/characters" className="hover:text-text">Characters</Link>
              <Link href="/models" className="hover:text-text">Models</Link>
            </nav>
            <div className="ml-auto text-[11px] text-mute">Renders carry AI-modification disclosure</div>
          </header>
          {children}
        </Providers>
      </body>
    </html>
  );
}
