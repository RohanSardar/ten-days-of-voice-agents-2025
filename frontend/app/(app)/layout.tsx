import { headers } from 'next/headers';
import { getAppConfig } from '@/lib/utils';

interface LayoutProps {
  children: React.ReactNode;
}

export default async function Layout({ children }: LayoutProps) {
  const hdrs = await headers();
  const { companyName, logo, logoDark } = await getAppConfig(hdrs);

  return (
    <>
      <header className="fixed top-0 left-0 z-50 hidden w-full flex-row justify-between p-6 md:flex">
        
        <span className="text-foreground font-mono text-xs font-bold tracking-wider uppercase">
          Day 7
        </span>

        <span className="text-foreground font-mono text-xs font-bold tracking-wider uppercase">
          Food & Grocery Ordering Voice Agent
        </span>

      </header>

      {children}
    </>
  );
}
